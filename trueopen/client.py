"""TrueOpen video API: submit a job, wait for it, download the clip once. Independent of ComfyUI."""

import io
import json
import logging
import re
import tempfile
import time
from pathlib import Path

import requests
from urllib3.filepost import encode_multipart_formdata

from .errors import SUPPORT, USAGE_URL, TrueOpenError, clip_lost, explain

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
# How long to keep asking for a job to be cancelled. Until the gateway confirms it, the job may still be billed.
CANCEL_WAIT = 60

FINAL_STATUSES = ("completed", "failed", "cancelled", "expired")

log = logging.getLogger("TrueOpen")


class Cancelled(Exception):
    """The user pressed cancel."""


class ApiError(TrueOpenError):
    def __init__(self, status, code, message, reason, retry_after=None):
        super().__init__(f"{message} [{reason}]")
        self.status, self.code, self.reason, self.retry_after = status, code, reason, retry_after


class ConnectionFailed(TrueOpenError):
    """No answer. `sent` is False when the request certainly never reached the server."""

    status = retry_after = None

    def __init__(self, reason, sent):
        super().__init__(f"Could not reach TrueOpen ({reason}). Check your internet connection and proxy settings.")
        self.reason, self.sent = reason, sent


class _Bearer(requests.auth.AuthBase):
    # Passing an auth object also stops requests from replacing the header with ~/.netrc credentials.
    def __init__(self, key):
        self._key = key

    def __call__(self, request):
        request.headers["Authorization"] = f"Bearer {self._key}"
        return request


class Client:
    item = "video"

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
            # The name is longer than a video's, because Windows limits the length of a path.
            with tempfile.TemporaryFile(dir=output_dir, prefix="checking-that-videos-can-be-saved-"):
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
            if not _was_billed(job):
                raise
            log.warning("[TrueOpen] Job %s had already finished and was billed, so it is not cancelled", job_id)
        _check_outcome(job_id, job)
        path = self._download(job_id, job.get("byte_length"), output_dir)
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
                    self._wait_for_slot(e, give_up_at)
                    continue
                # Without an error code the answer came from something in between, such as a proxy.
                if e.code is None and e.status >= 500:
                    raise TrueOpenError(_unknown_outcome(f"HTTP {e.status}")) from None
                raise TrueOpenError(f"{e} Nothing was billed.") from None
            except ConnectionFailed as e:
                raise TrueOpenError(_unknown_outcome("the connection was lost") if e.sent else f"{e} Nothing was billed.") from None
            # The ID becomes part of a URL and a file name.
            if not isinstance(job.get("id"), str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", job["id"]):
                raise TrueOpenError(_unknown_outcome("the server sent an unexpected answer"))
            return job

    def _wait_for_slot(self, error, give_up_at, at_least=0):
        """Wait as long as a 429 answer asks for, or give up."""
        delay = max(error.retry_after or DEFAULT_RETRY_AFTER, at_least)
        if time.monotonic() + delay > give_up_at:
            raise TrueOpenError(f"{error} Nothing was billed.") from None
        reasons = {"capacity_exceeded": "TrueOpen is at capacity", "trial_video_limit_exceeded": "Free trial limit reached"}
        reason = reasons.get(error.code, "Rate limit reached")
        self._show_status(f"{reason}, trying again in {delay:g} s")
        log.info("[TrueOpen] %s, trying again in %g s", reason, delay)
        self._sleep(delay)

    def _wait_until_finished(self, job):
        job_id = job["id"]
        created, expires = job.get("created_at"), job.get("expires_at")
        server_limit = expires - created + 60 if created and expires else 0
        give_up_at = time.monotonic() + max(MIN_JOB_WAIT, server_limit)
        delay = POLL_INTERVAL
        while job.get("status") not in FINAL_STATUSES:
            if time.monotonic() > give_up_at:
                job = self._cancel(job_id)
                return {**job, "error_code": "expired"} if job.get("error_code") == "cancelled" else job
            self._show_status("Waiting in the queue" if job.get("status") == "queued" else "Rendering video")
            self._sleep(delay)
            delay = POLL_INTERVAL
            try:
                job = self._json("GET", f"/v1/videos/{job_id}", timeout=(5, 7))
            except (ApiError, ConnectionFailed) as e:
                if e.status == 404:
                    raise _vanished(job_id) from None
                delay = _retry_delay(e)
                if delay is None:
                    raise TrueOpenError(f"{e} The video had already been submitted; check {USAGE_URL} to see if it was billed. Job ID {job_id}.") from None
        return job

    def _download(self, job_id, byte_length, output_dir):
        path = output_dir / f"{job_id}.mp4"
        self._show_status("Downloading video")
        incomplete = broken = False
        try:
            output_dir.mkdir(parents=True, exist_ok=True)  # it may have been deleted while the video was rendering
            # Opened before the request, because the gateway deletes the clip as it answers. "x" never touches an existing file.
            with open(path, "xb") as f:
                incomplete = True
                with self._open_clip(job_id) as response:
                    try:
                        for chunk in response.iter_content(1 << 16):
                            f.write(chunk)
                    except requests.RequestException:
                        broken = True
                size = f.tell()
            # The size decides: a connection can break after the last byte, and urllib3 1.x does not report one that ends early.
            if size != byte_length if isinstance(byte_length, int) else broken:
                raise clip_lost(job_id, f"The connection was lost while downloading the finished video ({size} of {byte_length or 'unknown'} bytes arrived).")
            incomplete = False
            return path
        except OSError as e:
            raise clip_lost(job_id, f"The finished video could not be saved to {path} ({e.strerror}).") from None
        finally:
            if incomplete:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _open_clip(self, job_id):
        """Start the only download the gateway allows. Pressing cancel does not stop this: the clip is already paid for."""
        give_up_at = time.monotonic() + CLIP_LIFETIME
        while True:
            try:
                return self._request("GET", f"/v1/videos/{job_id}/content", timeout=(10, 60), stream=True)
            except (ApiError, ConnectionFailed) as e:
                if e.status == 410:
                    raise clip_lost(job_id, "The finished video has expired or was already downloaded: TrueOpen keeps it for about 3 minutes and allows one download.") from None
                if e.status == 404:
                    raise clip_lost(job_id, "The finished video is no longer on the server, most likely because the server restarted.") from None
                delay = _retry_delay(e)
                if delay is None or time.monotonic() + delay > give_up_at:
                    raise clip_lost(job_id, f"The finished video could not be downloaded ({e.reason}).") from None
            time.sleep(delay)

    def _cancel(self, job_id):
        """Stop the job and return its final state, which is `completed` if it was too late."""
        self._show_status("Cancelling")
        give_up_at = time.monotonic() + CANCEL_WAIT
        while True:
            delay = POLL_INTERVAL
            try:
                job = self._json("POST", f"/v1/videos/{job_id}/cancel", timeout=(5, 10))
                if job.get("status") in FINAL_STATUSES:
                    log.info("[TrueOpen] Job %s cancel requested, status: %s", job_id, job["status"])
                    return job
                reason = f"status: {job.get('status')}"
            except (ApiError, ConnectionFailed) as e:
                if e.status == 404:
                    raise _vanished(job_id) from None
                delay, reason = _retry_delay(e), e.reason
            if delay is None or time.monotonic() + delay > give_up_at:
                raise TrueOpenError(
                    f"TrueOpen did not confirm that this video was stopped ({reason}), so it may still finish and be billed. "
                    f"Check {USAGE_URL} before running the workflow again. Job ID {job_id}."
                )
            time.sleep(delay)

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
            try:
                body = response.content
            except requests.RequestException:
                body = b""
        raise self._api_error(response.status_code, response.headers, body)

    def _api_error(self, status, headers, body):
        if 300 <= status < 400:
            return ApiError(status, None, "TrueOpen answered with an unexpected redirect, which was not followed. Check your proxy settings.", f"HTTP {status}")
        try:
            error = json.loads(body)["error"]
            code, param, detail = error.get("code"), error.get("param"), str(error.get("message") or "")
        except (ValueError, KeyError, TypeError, AttributeError):
            code, param, detail = None, None, ""
        fallback = {413: "request_too_large", 502: "service_unavailable", 503: "service_unavailable", 504: "service_unavailable"}
        # 451: the safety check refused the finished image; some gateway versions send it without a useful code.
        message = explain("content_policy" if status == 451 else code or fallback.get(status), detail, self.item)
        reason = ", ".join(str(x) for x in (code, param, f"HTTP {status}", headers.get("x-request-id")) if x)
        retry_after = headers.get("retry-after", "")
        return ApiError(status, code, self._hide_key(message), self._hide_key(reason), int(retry_after) if retry_after.isdigit() else None)

    def _hide_key(self, text):
        return text.replace(self._key, "***")

    def _sleep(self, seconds):
        until = time.monotonic() + seconds
        while True:
            if self._interrupted():
                raise Cancelled
            left = until - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, 0.25))


def _was_billed(job):
    # `expired` with any other code, or none, means the finished video was paid for and then dropped.
    # `failed` is always refunded, also with `buffer_full`: the gateway makes room for the video before it charges.
    return job["status"] == "completed" or (job["status"] == "expired" and job.get("error_code") not in ("expired", "hold_already_closed"))


def _check_outcome(job_id, job):
    status, code = job["status"], job.get("error_code")
    if status == "completed":
        return
    if _was_billed(job):
        raise clip_lost(job_id, explain(code) if code else "The finished video expired before it was downloaded.")
    raise TrueOpenError(f"{explain(code or status)} This video was not billed. Job ID {job_id}.")


def _retry_delay(error):
    """Seconds to wait before repeating a request about an existing job, or None if repeating it cannot help."""
    if error.status is None or error.status in (409, 429) or error.status >= 500:
        return min(error.retry_after or POLL_INTERVAL, MAX_PAUSE)
    return None


def _vanished(job_id):
    return TrueOpenError(
        f"TrueOpen no longer knows this video, most likely because the server restarted. An unfinished video is refunded "
        f"automatically. Check {USAGE_URL} before running the workflow again: if this video was billed, contact {SUPPORT} "
        f"with job ID {job_id}."
    )


def _unknown_outcome(reason):
    return (
        f"TrueOpen did not confirm the request ({reason}), so the video may or may not be running. It was not sent again, "
        f"to avoid paying twice. Check {USAGE_URL} before running the workflow again."
    )


def _never_sent(error):
    if isinstance(error, requests.ConnectTimeout) or "CERTIFICATE_VERIFY_FAILED" in str(error):
        return True
    cause = getattr(error.args[0], "reason", None) if error.args else None
    # With a proxy, urllib3 1.x wraps every connection error in ProxyError, even one that came after the upload.
    cause = getattr(cause, "original_error", cause)
    return type(cause).__name__ in ("NewConnectionError", "NameResolutionError", "ConnectTimeoutError") or "Tunnel connection failed" in str(cause)


def _usd(micro_usd):
    try:
        return f"{int(micro_usd) / 1_000_000:g}"
    except (TypeError, ValueError):
        return "unknown"
