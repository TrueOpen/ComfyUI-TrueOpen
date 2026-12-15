"""TrueOpen video API: submit a job, wait for it, download the clip once. Independent of ComfyUI."""

import io
import logging
import re
import tempfile
import time
from pathlib import Path

import requests
from urllib3.filepost import encode_multipart_formdata

from .errors import USAGE_URL, TrueOpenError, clip_lost, explain

API_BASE = "https://llm.trueopen.ai"

POLL_INTERVAL = 3
# A job may queue for 300 s and render for up to 180 s; the gateway closes it 30 s after that.
MIN_JOB_WAIT = 600
# Longest total time spent waiting for a free slot before the job is accepted.
MAX_RETRY_WAIT = 600
DEFAULT_RETRY_AFTER = 5
# The gateway never keeps a finished clip longer than this.
CLIP_LIFETIME = 300
# Waiting longer than this between two requests could let a finished clip expire.
MAX_PAUSE = 60

FINAL_STATUSES = ("completed", "failed", "cancelled", "expired")

log = logging.getLogger("TrueOpen")


class Cancelled(Exception):
    """The user pressed cancel."""


class ApiError(TrueOpenError):
    def __init__(self, status, code, message, retry_after=None):
        super().__init__(message)
        self.status, self.code, self.retry_after = status, code, retry_after


class ConnectionFailed(TrueOpenError):
    """No answer. `sent` is False when the request certainly never reached the server."""

    def __init__(self, reason, sent):
        super().__init__(f"Could not reach TrueOpen ({reason}). Check your internet connection and proxy settings.")
        self.sent = sent


class _Bearer(requests.auth.AuthBase):
    # Passing an auth object also stops requests from replacing the header with ~/.netrc credentials.
    def __init__(self, key):
        self._key = key

    def __call__(self, request):
        request.headers["Authorization"] = f"Bearer {self._key}"
        return request


class Client:
    def __init__(self, api_key, interrupted, show_status, base_url=API_BASE):
        """interrupted() tells whether the user pressed cancel; show_status(text) displays progress."""
        self._key = api_key
        self._interrupted = interrupted
        self._show_status = show_status
        self._base_url = base_url
        self._session = requests.Session()
        self._session.auth = _Bearer(api_key)
        self._session.headers["User-Agent"] = "ComfyUI-TrueOpen"

    def generate(self, fields, image, mime, output_dir):
        """Create one video and return the path it was saved to."""
        output_dir = Path(output_dir)
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=output_dir):
                pass
        except OSError as e:
            raise TrueOpenError(f"Cannot write to the output folder {output_dir} ({e.strerror}); nothing was billed.") from None

        job = self._submit(fields, image, mime)
        job_id = job["id"]
        log.info("[TrueOpen] Job %s accepted, estimated cost $%s", job_id, _usd(job.get("estimated_cost_micro_usd")))
        try:
            job = self._wait_until_finished(job)
        except Cancelled:
            job = self._cancel(job_id)
            if job.get("status") == "completed":
                path = self._download(job, output_dir)
                log.warning("[TrueOpen] Job %s had already finished and was billed, so the video was kept: %s", job_id, path)
            raise
        _check_outcome(job)
        path = self._download(job, output_dir)
        log.info("[TrueOpen] Job %s saved to %s", job_id, path)
        return path

    # ---------- steps ----------

    def _submit(self, fields, image, mime):
        body, content_type = encode_multipart_formdata({**fields, "image": (f"image.{mime.split('/')[1]}", image, mime)})
        self._show_status("Uploading image")
        give_up_at = time.monotonic() + MAX_RETRY_WAIT
        while True:
            if self._interrupted():
                raise Cancelled
            try:
                # A file object is sent in small blocks, so the timeout applies per block and slow uplinks still work.
                job = self._json("POST", "/v1/videos", data=io.BytesIO(body), headers={"Content-Type": content_type}, timeout=(15, 120))
            except ApiError as e:
                if e.status == 429:
                    delay = e.retry_after or DEFAULT_RETRY_AFTER
                    if time.monotonic() + delay > give_up_at:
                        raise TrueOpenError(f"{e} Nothing was billed.") from None
                    reason = "TrueOpen is at capacity" if e.code == "capacity_exceeded" else "Rate limit reached"
                    self._show_status(f"{reason}, trying again in {delay:g} s")
                    log.info("[TrueOpen] %s, trying again in %g s", reason, delay)
                    self._sleep(delay)
                    continue
                if e.code is None and e.status in (502, 504):
                    raise TrueOpenError(_unknown_outcome(f"HTTP {e.status}")) from None
                raise
            except ConnectionFailed as e:
                raise TrueOpenError(_unknown_outcome("the connection was lost") if e.sent else f"{e} Nothing was billed.") from None
            # The ID becomes part of a URL and a file name.
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", str(job.get("id"))):
                raise TrueOpenError(_unknown_outcome("the server sent an unexpected answer"))
            return job

    def _wait_until_finished(self, job):
        job_id = job["id"]
        server_limit = job.get("expires_at", 0) - job.get("created_at", 0) + 60
        give_up_at = time.monotonic() + max(MIN_JOB_WAIT, server_limit)
        while job.get("status") not in FINAL_STATUSES:
            if time.monotonic() > give_up_at:
                job = self._cancel(job_id)
                if job.get("status") == "completed":
                    return job
                raise TrueOpenError(f"{explain('expired')} Job ID {job_id}.")
            self._show_status("Waiting in the queue" if job.get("status") == "queued" else "Rendering video")
            delay = POLL_INTERVAL
            while True:
                self._sleep(delay)
                try:
                    job = self._json("GET", f"/v1/videos/{job_id}", timeout=(10, 30))
                    break
                except ConnectionFailed:
                    delay = POLL_INTERVAL
                except ApiError as e:
                    if e.status == 404:
                        raise TrueOpenError(
                            f"TrueOpen no longer knows this video, most likely because the server restarted. Unfinished videos are "
                            f"refunded automatically; you can check at {USAGE_URL}. Run the workflow again. Job ID {job_id}."
                        ) from None
                    if e.status != 429 and e.status < 500:
                        raise
                    delay = min(e.retry_after or POLL_INTERVAL, MAX_PAUSE)
                if time.monotonic() > give_up_at:
                    break
        return job

    def _download(self, job, output_dir):
        """Fetch the clip. The gateway deletes it as it answers, so a started download cannot be repeated."""
        job_id = job["id"]
        path = output_dir / f"{job_id}.mp4"
        partial = output_dir / f"{job_id}.mp4.part"
        self._show_status("Downloading video")
        give_up_at = time.monotonic() + CLIP_LIFETIME
        try:
            # Opened first: if the file cannot be created, the clip is still on the server.
            with open(partial, "wb") as f:
                while True:
                    try:
                        response = self._request("GET", f"/v1/videos/{job_id}/content", timeout=(10, 60), stream=True)
                        break
                    except TrueOpenError as e:
                        status = getattr(e, "status", None)
                        if status in (404, 410):
                            raise clip_lost(job_id, "The finished video is no longer on the server: it expired or was already downloaded.") from None
                        retryable = status is None or status in (409, 429) or status >= 500
                        if not retryable or self._interrupted() or time.monotonic() > give_up_at:
                            raise
                        time.sleep(min(getattr(e, "retry_after", None) or POLL_INTERVAL, MAX_PAUSE))
                try:
                    with response:
                        for chunk in response.iter_content(1 << 16):
                            f.write(chunk)
                except requests.RequestException:
                    raise clip_lost(job_id, "The connection was lost while downloading the video.") from None
                size = f.tell()
            if job.get("byte_length") not in (None, size):
                raise clip_lost(job_id, f"The video arrived incomplete ({size} of {job['byte_length']} bytes).")
            partial.replace(path)
        except OSError as e:
            raise clip_lost(job_id, f"The video could not be written to {path} ({e.strerror}).") from None
        finally:
            partial.unlink(missing_ok=True)
        return path

    def _cancel(self, job_id):
        """Ask the gateway to stop the job and return its final state ({} if unknown)."""
        self._show_status("Cancelling")
        for _ in range(3):
            try:
                job = self._json("POST", f"/v1/videos/{job_id}/cancel", timeout=(10, 30))
                log.info("[TrueOpen] Job %s cancel requested, status: %s", job_id, job.get("status"))
                return job
            except TrueOpenError as e:
                if getattr(e, "status", 500) < 500:
                    break
                time.sleep(min(POLL_INTERVAL, 1))
        log.warning("[TrueOpen] Could not confirm that job %s was cancelled. It may still finish and be billed; see %s", job_id, USAGE_URL)
        return {}

    # ---------- HTTP ----------

    def _json(self, method, path, **kwargs):
        with self._request(method, path, **kwargs) as response:
            try:
                data = response.json()
            except (ValueError, requests.RequestException):
                data = None
        if not isinstance(data, dict):
            raise ConnectionFailed("unreadable answer", sent=True)
        return data

    def _request(self, method, path, **kwargs):
        try:
            response = self._session.request(method, self._base_url + path, allow_redirects=False, **kwargs)
        except requests.RequestException as e:
            raise ConnectionFailed(type(e).__name__, sent=not _never_sent(e)) from None
        if response.status_code in (200, 202):
            return response
        with response:
            raise self._api_error(response)

    def _api_error(self, response):
        status = response.status_code
        if 300 <= status < 400:
            return ApiError(status, None, "TrueOpen answered with an unexpected redirect, which was not followed. Check your proxy settings.")
        try:
            error = response.json()["error"]
            code, detail = error.get("code"), str(error.get("message") or "")
        except (ValueError, KeyError, TypeError, AttributeError, requests.RequestException):
            code, detail = None, ""
        message = explain(code or ("service_unavailable" if status in (502, 503, 504) else None), detail)
        reference = ", ".join(str(x) for x in (code, f"HTTP {status}", response.headers.get("x-request-id")) if x)
        retry_after = response.headers.get("retry-after", "")
        return ApiError(status, code, f"{message} [{reference}]".replace(self._key, "***"), int(retry_after) if retry_after.isdigit() else None)

    def _sleep(self, seconds):
        until = time.monotonic() + seconds
        while True:
            if self._interrupted():
                raise Cancelled
            left = until - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, 0.25))


def _check_outcome(job):
    status, code = job["status"], job.get("error_code")
    if status == "completed":
        return
    if status == "expired" and code not in ("expired", "hold_already_closed"):
        # The video was finished and paid for, then dropped before it was downloaded.
        raise clip_lost(job["id"], explain(code) if code else "The finished video expired before it was downloaded.")
    raise TrueOpenError(f"{explain(code)} This video was not billed. Job ID {job['id']}.")


def _unknown_outcome(reason):
    return (
        f"TrueOpen did not confirm the request ({reason}), so the video may or may not be running. It was not sent again, "
        f"to avoid paying twice. Check {USAGE_URL} before running the workflow again."
    )


def _never_sent(error):
    if isinstance(error, (requests.ConnectTimeout, requests.exceptions.ProxyError)) or "CERTIFICATE_VERIFY_FAILED" in str(error):
        return True
    cause = getattr(error.args[0], "reason", None) if error.args else None
    return type(cause).__name__ in ("NewConnectionError", "NameResolutionError")


def _usd(micro_usd):
    try:
        return f"{int(micro_usd) / 1_000_000:g}"
    except (TypeError, ValueError):
        return "unknown"
