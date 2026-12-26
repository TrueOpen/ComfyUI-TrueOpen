import logging
import time

import pytest
from conftest import KEY, clip, error, job

from trueopen import client as client_module
from trueopen.client import API_BASE, Cancelled, Client
from trueopen.errors import TrueOpenError

JOBS = "/v1/videos"
JOB = "/v1/videos/vid_abc123"
CONTENT = JOB + "/content"
CANCEL = JOB + "/cancel"
SHIPPED_POLL_INTERVAL = client_module.POLL_INTERVAL
FIELDS = {"model": "wan-ai/wan2.2-i2v-a14b", "prompt": "a cat \u732b", "duration_seconds": "5", "seed": "7"}


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(client_module, "POLL_INTERVAL", 0.01)
    monkeypatch.setattr(client_module, "DEFAULT_RETRY_AFTER", 0.01)
    monkeypatch.setattr(client_module, "CANCEL_WAIT", 0.5)
    monkeypatch.setattr(client_module, "CLIP_LIFETIME", 2)


@pytest.fixture
def http_proxy(monkeypatch):
    for name in ("NO_PROXY", "no_proxy", "HTTP_PROXY", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    return lambda url: monkeypatch.setenv("http_proxy", url)


@pytest.fixture
def run(gateway, tmp_path):
    def _run(interrupted=lambda: False, status=lambda text: None):
        return Client(KEY, interrupted, status, base_url=gateway.url).generate(
            FIELDS, b"\x89PNG-image", "image/png", tmp_path / "out"
        )

    return _run


def script(gateway, polls, content=None, submit=None):
    gateway.on("POST", JOBS, *(submit or [job("queued")]))
    gateway.on("GET", JOB, *polls)
    gateway.on("GET", CONTENT, *(content or [clip()]))
    gateway.on("POST", CANCEL, job("cancelled", error_code="cancelled"))


# ---------- happy path ----------


def test_service_address_is_fixed_https():
    assert API_BASE == "https://llm.trueopen.ai"


def test_polls_then_downloads_once(gateway, run, tmp_path):
    data = clip()[2]
    script(gateway, [job("queued"), job("processing"), job("completed", byte_length=len(data))])
    path = run()
    assert path == tmp_path / "out" / "vid_abc123.mp4"
    assert path.read_bytes() == data
    assert gateway.count("GET", CONTENT) == 1
    assert [m for m, p, *_ in gateway.requests][-1] == "GET" and gateway.requests[-1][1] == CONTENT
    assert list(path.parent.iterdir()) == [path]  # no partial file left behind
    content_headers = {k.lower() for k in gateway.requests[-1][2]}
    assert "range" not in content_headers


def test_submit_sends_inline_multipart_image(gateway, run):
    script(gateway, [job("completed")])
    run()
    _, _, headers, body = gateway.requests[0]
    headers = {k.lower(): v for k, v in headers.items()}
    assert headers["authorization"] == f"Bearer {KEY}"
    assert headers["content-type"].startswith("multipart/form-data; boundary=")
    assert headers["content-length"] == str(len(body))
    assert b'name="image"; filename="image.png"' in body and b"\x89PNG-image" in body
    assert "a cat \u732b".encode() in body


def test_netrc_does_not_replace_the_key(gateway, run, tmp_path, monkeypatch):
    (tmp_path / "netrc").write_text("machine 127.0.0.1 login someone password else\n")
    monkeypatch.setenv("NETRC", str(tmp_path / "netrc"))
    script(gateway, [job("completed")])
    run()
    for _, _, headers, _ in gateway.requests:
        assert {k.lower(): v for k, v in headers.items()}["authorization"] == f"Bearer {KEY}"


def test_intervals_and_limits_match_the_gateway():
    assert SHIPPED_POLL_INTERVAL <= 10
    assert client_module.MIN_JOB_WAIT > 300 + 180 + 30  # queue limit + longest render + the gateway's own grace


# ---------- waiting and retrying ----------


@pytest.mark.parametrize("code, words", [("rate_limit_exceeded", "rate limit"), ("capacity_exceeded", "capacity"), ("trial_video_limit_exceeded", "free trial")])
def test_429_waits_for_retry_after_then_succeeds(gateway, run, code, words):
    script(gateway, [job("completed")], submit=[error(429, code, retry_after="1"), job("queued")])
    seen = []
    started = time.monotonic()
    run(status=seen.append)
    assert time.monotonic() - started >= 1
    assert gateway.count("POST", JOBS) == 2
    assert any(words in text.lower() for text in seen)


@pytest.mark.parametrize("code, words", [("rate_limit_exceeded", "rate limit"), ("capacity_exceeded", "at capacity"), ("trial_video_limit_exceeded", "free trial")])
def test_429_gives_up_with_its_own_message(gateway, run, monkeypatch, code, words):
    monkeypatch.setattr(client_module, "MAX_RETRY_WAIT", 0)
    script(gateway, [], submit=[error(429, code, retry_after="1")])
    with pytest.raises(TrueOpenError) as e:
        run()
    assert words in str(e.value).lower() and code in str(e.value)
    assert "not billed" in str(e.value).lower() or "nothing was billed" in str(e.value).lower()


def test_daily_trial_limit_is_explained_at_once(gateway, run):
    script(gateway, [], submit=[error(429, "trial_video_limit_exceeded", "Free trial accounts can create up to 3 videos per day (UTC). Try again after 00:00 UTC.", retry_after="40000")])
    with pytest.raises(TrueOpenError) as e:
        run(interrupted=lambda: gateway.count("POST", JOBS) > 0)  # fails at once, instead of waiting, if the node does not stop
    for words in ["after 00:00 UTC", "https://platform.trueopen.ai/billing", "Nothing was billed"]:
        assert words in str(e.value)
    assert gateway.count("POST", JOBS) == 1


def test_polling_survives_network_and_server_errors(gateway, run):
    script(gateway, ["drop", error(503, "service_unavailable"), error(429, "rate_limit_exceeded", retry_after="0"), job("completed")])
    assert run().exists()


def test_409_while_downloading_is_not_an_error(gateway, run):
    script(gateway, [job("completed")], content=[error(409, "video_not_ready"), clip()])
    assert run().exists()


@pytest.mark.parametrize("created_at", [None, 1000])
@pytest.mark.parametrize("expires_at", [None, 1510])
def test_missing_timestamps_fall_back_to_the_minimum_wait(gateway, run, monkeypatch, created_at, expires_at):
    monkeypatch.setattr(client_module, "MIN_JOB_WAIT", 0)
    script(gateway, [job("processing")] * 3 + [job("completed")], submit=[job("queued", created_at=created_at, expires_at=expires_at)])
    if created_at and expires_at:
        assert run().exists()
    else:
        with pytest.raises(TrueOpenError, match="did not finish in time"):
            run()


def test_every_request_uses_the_id_from_the_submission(gateway, run, tmp_path):
    script(gateway, [job("completed", id="../../evil")])
    assert run() == tmp_path / "out" / "vid_abc123.mp4"


@pytest.fixture
def overdue(gateway, monkeypatch):
    monkeypatch.setattr(client_module, "MIN_JOB_WAIT", 0)
    late = {"created_at": 1000, "expires_at": 940}
    script(gateway, [job("processing", **late)], submit=[job("queued", **late)])


def test_deadline_cancels_the_job(gateway, run, overdue):
    with pytest.raises(TrueOpenError, match="did not finish in time.*not billed"):
        run()
    assert gateway.count("POST", CANCEL) == 1


def test_deadline_keeps_the_reason_the_server_gave(gateway, run, overdue):
    gateway.on("POST", CANCEL, job("cancelled", error_code="revoked"))
    with pytest.raises(TrueOpenError, match="key or account was disabled.*not billed"):
        run()


def test_deadline_without_a_confirmed_cancel_warns_about_billing(gateway, run, overdue):
    gateway.on("POST", CANCEL, error(503, "service_unavailable"))
    with pytest.raises(TrueOpenError) as e:
        run()
    assert "may still finish and be billed" in str(e.value) and "vid_abc123" in str(e.value)
    assert "not billed" not in str(e.value)


def test_deadline_reached_just_after_the_video_finished_keeps_it(gateway, run, overdue):
    gateway.on("POST", CANCEL, job("completed"))
    assert run().exists()


# ---------- submit failures ----------


@pytest.mark.parametrize(
    "status, code, expected",
    [
        (401, "invalid_api_key", ["API key", "https://platform.trueopen.ai/keys"]),
        (402, "insufficient_quota", ["balance", "https://platform.trueopen.ai/billing"]),
        (402, "credit_limit_exceeded", ["credit left", "this video", "settle your balance", "support@trueopen.ai"]),
        (402, "trial_credit_not_allowed", ["trial", "https://platform.trueopen.ai/billing"]),
        (403, "account_disabled", ["disabled", "support@trueopen.ai"]),
        (400, "content_policy", ["content policy", "same request"]),
        (404, "model_not_found", ["model", "/v1/models?modality=video"]),
        (413, "request_too_large", ["too large"]),
        (413, None, ["too large"]),  # refused by a proxy in front of the gateway
        (503, "service_unavailable", ["temporarily unavailable"]),
        (500, "internal_error", ["server says no", "later", "support@trueopen.ai"]),
    ],
)
def test_submit_errors_are_explained_and_not_retried(gateway, run, status, code, expected):
    script(gateway, [], submit=[error(status, code, x_request_id="req_42")])
    with pytest.raises(TrueOpenError) as e:
        run()
    for words in expected:
        assert words.lower() in str(e.value).lower()
    assert (code or "HTTP 413") in str(e.value) and "req_42" in str(e.value)
    assert "Nothing was billed" in str(e.value)
    assert KEY not in str(e.value)
    assert gateway.count("POST", JOBS) == 1


def test_the_server_says_why_an_image_is_too_large(gateway, run):
    script(gateway, [], submit=[error(413, "request_too_large", "Image has too many pixels.")])
    with pytest.raises(TrueOpenError, match="too large.*Use a smaller one.*Image has too many pixels.*Nothing was billed"):
        run()


def test_content_policy_does_not_suggest_retrying(gateway, run):
    script(gateway, [], submit=[error(400, "content_policy")])
    with pytest.raises(TrueOpenError) as e:
        run()
    assert "try again" not in str(e.value).lower() and "retry" not in str(e.value).lower()


def test_invalid_parameter_names_the_parameter(gateway, run):
    script(gateway, [], submit=[error(400, "invalid_parameter", "must be a non-empty string.", param="prompt")])
    with pytest.raises(TrueOpenError, match=r"must be a non-empty string.*invalid_parameter, prompt"):
        run()


@pytest.mark.parametrize("response", ["drop", (502, {}, b"<html>bad gateway</html>"), (504, {}, b"<html></html>")])
def test_unknown_submit_outcome_is_never_resent(gateway, run, response):
    # The job may exist and be billed, so sending again could charge twice
    script(gateway, [], submit=[response])
    with pytest.raises(TrueOpenError) as e:
        run()
    assert "https://platform.trueopen.ai/usage" in str(e.value)
    assert gateway.count("POST", JOBS) == 1


def test_unreachable_server_says_nothing_was_billed(tmp_path):
    c = Client(KEY, lambda: False, lambda text: None, base_url="http://127.0.0.1:1")
    with pytest.raises(TrueOpenError) as e:
        c.generate(FIELDS, b"x", "image/png", tmp_path)
    assert "nothing was billed" in str(e.value).lower()


def test_unreachable_proxy_says_nothing_was_billed(tmp_path, http_proxy):
    http_proxy("http://127.0.0.1:1")
    c = Client(KEY, lambda: False, lambda text: None, base_url="http://trueopen.invalid")
    with pytest.raises(TrueOpenError, match="Nothing was billed"):
        c.generate(FIELDS, b"x", "image/png", tmp_path)


def test_proxy_that_drops_the_connection_leaves_the_outcome_unknown(gateway, tmp_path, http_proxy):
    http_proxy(gateway.url)
    gateway.on("POST", "http://trueopen.invalid/v1/videos", "drop")
    c = Client(KEY, lambda: False, lambda text: None, base_url="http://trueopen.invalid")
    with pytest.raises(TrueOpenError, match="may or may not be running"):
        c.generate(FIELDS, b"x", "image/png", tmp_path)
    assert len(gateway.requests) == 1


def test_redirects_are_not_followed(gateway, run):
    script(gateway, [], submit=[(302, {"location": gateway.url + "/elsewhere"}, b"")])
    gateway.on("GET", "/elsewhere", job("queued"))
    gateway.on("POST", "/elsewhere", job("queued"))
    with pytest.raises(TrueOpenError, match="redirect"):
        run()
    assert len(gateway.requests) == 1


# ---------- job outcomes ----------


@pytest.mark.parametrize(
    "view, expected",
    [
        (dict(status="failed", error_code="gateway_shutdown"), ["restarted", "not billed"]),
        (dict(status="failed", error_code="capacity_exceeded"), ["capacity", "not billed"]),
        (dict(status="failed", error_code="service_unavailable"), ["unavailable", "not billed"]),
        (dict(status="failed", error_code="upstream_timeout"), ["too long", "not billed"]),
        (dict(status="failed", error_code="upstream_502"), ["upstream_502", "Run the workflow again", "not billed"]),
        # The gateway makes room for the finished video before it charges, and refunds the job if there is none.
        (dict(status="failed", error_code="buffer_full"), ["no room", "Run the workflow again", "not billed"]),
        (dict(status="failed", error_code="item_too_large"), ["item_too_large", "Run the workflow again", "not billed"]),
        (dict(status="failed"), ["failed", "Run the workflow again", "not billed"]),
        (dict(status="cancelled", error_code="revoked"), ["key", "not billed"]),
        (dict(status="cancelled", error_code="cancelled"), ["cancelled", "not billed"]),
        (dict(status="expired", error_code="expired"), ["did not finish in time", "not billed"]),
        (dict(status="expired", error_code="hold_already_closed"), ["did not finish in time", "not billed"]),
    ],
)
def test_unfinished_jobs_are_not_billed(gateway, run, view, expected):
    script(gateway, [job(**view)])
    with pytest.raises(TrueOpenError) as e:
        run()
    for words in [*expected, "vid_abc123"]:
        assert words in str(e.value)
    assert gateway.count("GET", CONTENT) == 0


def test_job_that_vanished_covers_both_billing_outcomes(gateway, run):
    # The restart may have hit before the video finished (refunded) or just after (billed)
    script(gateway, [job("processing"), error(404, "video_not_found")])
    with pytest.raises(TrueOpenError) as e:
        run()
    for words in ["restarted", "refunded", "https://platform.trueopen.ai/usage", "if this video was billed", "support@trueopen.ai", "vid_abc123"]:
        assert words in str(e.value)


@pytest.mark.parametrize("polls, content, reason", [
    ([job("expired")], None, "expired before it was downloaded"),
    ([job("completed")], [error(410, "video_content_gone")], "expired or was already downloaded"),
    ([job("completed")], [error(404, "video_not_found")], "server restarted"),
    ([job("expired", error_code="account_disabled")], None, "account is disabled"),
])
def test_lost_clip_says_it_was_billed_and_who_to_contact(gateway, run, polls, content, reason):
    script(gateway, polls, content)
    with pytest.raises(TrueOpenError) as e:
        run()
    for words in [reason, "was billed", "support@trueopen.ai", "vid_abc123"]:
        assert words in str(e.value)


def test_key_revoked_while_polling(gateway, run):
    script(gateway, [error(401, "invalid_api_key")])
    with pytest.raises(TrueOpenError) as e:
        run()
    for words in ["API key", "already been submitted", "https://platform.trueopen.ai/usage", "vid_abc123"]:
        assert words in str(e.value)


# ---------- download ----------


def test_download_retries_until_the_server_answers(gateway, run):
    script(gateway, [job("completed")], content=["drop", error(502, None), clip()])
    assert run().exists()


@pytest.mark.parametrize("answer", [error(503, "service_unavailable"), error(401, "invalid_api_key"), "drop"])
def test_download_that_never_starts_is_reported_as_billed(gateway, run, monkeypatch, answer):
    monkeypatch.setattr(client_module, "CLIP_LIFETIME", 0)
    script(gateway, [job("completed")], content=[answer])
    with pytest.raises(TrueOpenError) as e:
        run()
    for words in ["was billed", "support@trueopen.ai", "vid_abc123"]:
        assert words in str(e.value)
    assert "Run the workflow again" not in str(e.value)  # that would buy a second video


def test_truncated_download_is_reported_and_leaves_no_file(gateway, run, tmp_path):
    script(gateway, [job("completed", byte_length=len(clip()[2]))], content=[clip(x_truncate="5")])
    with pytest.raises(TrueOpenError) as e:
        run()
    assert "support@trueopen.ai" in str(e.value)
    assert gateway.count("GET", CONTENT) == 1  # the only copy is gone, asking again cannot help
    assert list((tmp_path / "out").iterdir()) == []


@pytest.mark.parametrize("byte_length, kept", [(22, True), (23, False), (None, False)])
def test_connection_lost_before_the_final_chunk(gateway, run, byte_length, kept):
    data = clip()[2]
    chunk = clip(b"%x\r\n%s\r\n" % (len(data), data), transfer_encoding="chunked")
    script(gateway, [job("completed", byte_length=byte_length)], content=[chunk])
    assert len(data) == 22
    if kept:
        assert run().read_bytes() == data
    else:
        with pytest.raises(TrueOpenError, match="22 of (23|unknown) bytes arrived.*was billed"):
            run()


def test_wrong_size_is_not_saved_as_a_good_clip(gateway, run, tmp_path):
    script(gateway, [job("completed", byte_length=999)])
    with pytest.raises(TrueOpenError, match="support@trueopen.ai"):
        run()
    assert list((tmp_path / "out").iterdir()) == []


def test_unwritable_output_folder_fails_before_submitting(gateway, tmp_path):
    (tmp_path / "file").write_text("")
    script(gateway, [job("completed")])
    with pytest.raises(TrueOpenError, match="nothing was billed"):
        Client(KEY, lambda: False, lambda text: None, base_url=gateway.url).generate(
            FIELDS, b"x", "image/png", tmp_path / "file" / "out"
        )
    assert gateway.requests == []


def test_read_only_output_folder_fails_before_submitting(gateway, run, monkeypatch):
    def refuse(**kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(client_module.tempfile, "TemporaryFile", refuse)
    script(gateway, [job("completed")])
    with pytest.raises(TrueOpenError, match="nothing was billed"):
        run()
    assert gateway.requests == []


def test_output_folder_deleted_while_rendering_is_created_again(gateway, run, tmp_path):
    script(gateway, [lambda: (tmp_path / "out").rmdir() or job("completed")])
    assert run().exists()


def test_clip_that_cannot_be_saved_is_reported_as_billed(gateway, run, tmp_path):
    existing = tmp_path / "out" / "vid_abc123.mp4"
    existing.parent.mkdir()
    existing.write_text("someone else's file")
    script(gateway, [job("completed")])
    with pytest.raises(TrueOpenError, match="could not be saved.*was billed.*vid_abc123"):
        run()
    assert gateway.count("GET", CONTENT) == 0
    assert existing.read_text() == "someone else's file"


@pytest.mark.parametrize("bad_id", ["../../evil", None, ""])
def test_unusable_job_id_is_refused(gateway, run, bad_id):
    script(gateway, [], submit=[job("queued", id=bad_id)])
    with pytest.raises(TrueOpenError):
        run()
    assert len(gateway.requests) == 1


# ---------- cancel ----------


def test_cancel_while_rendering(gateway, run):
    script(gateway, [job("processing")])
    with pytest.raises(Cancelled):
        run(interrupted=lambda: gateway.count("GET", JOB) >= 2)
    assert gateway.count("POST", CANCEL) == 1
    assert gateway.count("GET", CONTENT) == 0


def test_cancel_during_submit_still_cancels_the_job(gateway, run):
    script(gateway, [job("queued")])
    with pytest.raises(Cancelled):
        run(interrupted=lambda: gateway.count("POST", JOBS) >= 1)
    assert gateway.count("POST", CANCEL) == 1


def test_cancel_while_waiting_for_a_slot_creates_nothing(gateway, run):
    script(gateway, [], submit=[error(429, "capacity_exceeded", retry_after="30")])
    started = time.monotonic()
    with pytest.raises(Cancelled):
        run(interrupted=lambda: gateway.count("POST", JOBS) >= 1)
    assert time.monotonic() - started < 5
    assert gateway.count("POST", CANCEL) == 0


def test_cancel_too_late_keeps_the_paid_clip(gateway, run, tmp_path, caplog):
    # Returned like any other result, so ComfyUI caches it and stops before the next node by itself
    script(gateway, [job("processing")], content=[error(409, "video_not_ready"), "drop", clip()])
    gateway.on("POST", CANCEL, job("completed"))
    caplog.set_level(logging.INFO)
    assert run(interrupted=lambda: gateway.count("GET", JOB) >= 1) == tmp_path / "out" / "vid_abc123.mp4"
    assert "already finished" in caplog.text


@pytest.mark.parametrize("code", [None, "account_disabled"])
def test_cancel_after_the_paid_clip_was_dropped_says_it_was_billed(gateway, run, code):
    script(gateway, [job("processing")])
    gateway.on("POST", CANCEL, job("expired", error_code=code))
    with pytest.raises(TrueOpenError, match="was billed.*support@trueopen.ai.*vid_abc123"):
        run(interrupted=lambda: gateway.count("GET", JOB) >= 1)


@pytest.mark.parametrize("first", [
    error(429, "rate_limit_exceeded", retry_after="0"),
    error(503, "service_unavailable"),
    "drop",
    job("processing"),  # the gateway could not close the hold yet
])
def test_cancel_is_repeated_until_confirmed(gateway, run, first):
    script(gateway, [job("processing")])
    gateway.on("POST", CANCEL, first, job("cancelled", error_code="cancelled"))
    with pytest.raises(Cancelled):
        run(interrupted=lambda: gateway.count("GET", JOB) >= 1)
    assert gateway.count("POST", CANCEL) == 2


def test_cancel_of_a_job_that_vanished(gateway, run):
    script(gateway, [job("processing")])
    gateway.on("POST", CANCEL, error(404, "video_not_found"))
    with pytest.raises(TrueOpenError, match="no longer knows this video.*vid_abc123"):
        run(interrupted=lambda: gateway.count("GET", JOB) >= 1)


@pytest.mark.parametrize("answer, reason", [
    (error(503, "service_unavailable"), "HTTP 503"),
    (error(401, "invalid_api_key"), "invalid_api_key"),
    (job("processing"), "status: processing"),
])
def test_unconfirmed_cancel_is_shown_to_the_user(gateway, run, answer, reason):
    script(gateway, [job("processing")])
    gateway.on("POST", CANCEL, answer)
    with pytest.raises(TrueOpenError, match=f"{reason}.*may still finish and be billed.*vid_abc123"):
        run(interrupted=lambda: gateway.count("GET", JOB) >= 1)


# ---------- secrets ----------


def test_key_never_reaches_the_log(gateway, run, caplog):
    caplog.set_level(logging.DEBUG)
    script(gateway, [job("completed")])
    run()
    assert "vid_abc123" in caplog.text and "$0.18" in caplog.text
    assert KEY not in caplog.text


def test_key_echoed_by_a_server_is_masked(gateway, run):
    script(gateway, [], submit=[error(500, "internal_error", f"bad header Bearer {KEY}")])
    with pytest.raises(TrueOpenError) as e:
        run()
    assert KEY not in str(e.value)
