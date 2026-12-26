import contextlib
import gc
import json
import select
import socket
import ssl
import subprocess
import threading
import time

import pytest
from conftest import KEY, error, image_answer, image_models

from trueopen import client as client_module
from trueopen import image_client as image_module
from trueopen.client import API_BASE, Cancelled
from trueopen.errors import TrueOpenError
from trueopen.image_client import ImageClient

MODELS = "/v1/models?modality=image"
IMAGES = "/v1/images/generations"
FIELDS = {"prompt": "a café", "negative_prompt": "", "size": "832x1024", "seed": 7}


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(client_module, "DEFAULT_RETRY_AFTER", 0.01)
    monkeypatch.setattr(image_module, "MIN_RETRY_WAIT", 0.01)


@pytest.fixture(autouse=True)
def no_proxy_settings(monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def run(gateway):
    gateway.on("GET", MODELS, image_models("onomaai/illustrious-xl-2.0"))

    def _run(*answers, interrupted=lambda: False, status=lambda text: None):
        if answers:
            gateway.on("POST", IMAGES, *answers)
        return ImageClient(KEY, interrupted, status, base_url=gateway.url).generate(FIELDS)

    return _run


def headers_of(request):
    return {k.lower(): v for k, v in request[2].items()}


# ---------- happy path ----------


def test_service_address_is_fixed_https():
    assert ImageClient(KEY, None, None)._base_url == API_BASE


def test_one_request_returns_the_image(gateway, run):
    picture = run(image_answer())
    assert (picture.size, picture.mode, picture.getpixel((0, 0))) == ((64, 48), "RGB", (255, 0, 0))
    assert [(m, p) for m, p, *_ in gateway.requests] == [("GET", MODELS), ("POST", IMAGES)]
    post = gateway.requests[1]
    assert headers_of(post)["authorization"] == f"Bearer {KEY}"
    assert json.loads(post[3]) == {**FIELDS, "model": "onomaai/illustrious-xl-2.0"}


def test_works_while_an_event_loop_is_running(run):
    # ComfyUI runs nodes inside its own event loop
    import asyncio

    async def node():
        return run(image_answer())

    assert asyncio.run(node()).size == (64, 48)


def test_netrc_does_not_replace_the_key(gateway, run, tmp_path, monkeypatch):
    (tmp_path / "netrc").write_text("machine 127.0.0.1 login someone password else\n")
    monkeypatch.setenv("NETRC", str(tmp_path / "netrc"))
    run(image_answer())
    assert all(headers_of(r)["authorization"] == f"Bearer {KEY}" for r in gateway.requests)


# ---------- choosing the model ----------


def test_other_image_models_are_not_used(gateway, run):
    gateway.on("GET", MODELS, image_models("flux/flux-dev", "illustrious/xl"))
    run(image_answer())
    assert json.loads(gateway.requests[1][3])["model"] == "illustrious/xl"


@pytest.mark.parametrize("listing", [image_models(), (200, {"content-type": "application/json"}, b'{"data": null}')])
def test_an_empty_listing_names_both_possible_causes(gateway, run, listing):
    gateway.on("GET", MODELS, listing)
    with pytest.raises(TrueOpenError, match=r"lists no image model.*Check which models the key may use at https://platform\.trueopen\.ai/keys\. If https://llm\.trueopen\.ai/v1/models\?modality=image is empty in a browser too, .*not available at the moment.*Nothing was billed"):
        run(image_answer())
    assert gateway.count("POST", IMAGES) == 0


def test_only_other_image_models_online(gateway, run):
    gateway.on("GET", MODELS, image_models("flux/flux-dev"))
    with pytest.raises(TrueOpenError, match="image model is not available.*modality=image"):
        run(image_answer())
    assert gateway.count("POST", IMAGES) == 0


@pytest.mark.parametrize("listing", [b"", b"[]", b'{"data": 1}', b'{"data": [{}]}', b'{"data": [{"id": null}]}'])
def test_an_unreadable_listing_is_explained(gateway, run, listing):
    gateway.on("GET", MODELS, (200, {"content-type": "application/json"}, listing))
    with pytest.raises(TrueOpenError, match="unreadable answer.*Nothing was billed"):
        run(image_answer())


def test_the_price_is_logged(run, caplog):
    caplog.set_level("INFO", "TrueOpen")
    run(image_answer())
    assert "$0.02" in caplog.text and "onomaai/illustrious-xl-2.0" in caplog.text and KEY not in caplog.text


@pytest.mark.parametrize("answer, words", [(error(401, "invalid_api_key"), "platform.trueopen.ai/keys"), (error(403, "account_disabled"), "disabled"), ("drop", "Could not reach TrueOpen")])
def test_a_failed_listing_is_explained_and_creates_nothing(gateway, run, answer, words):
    gateway.on("GET", MODELS, answer)
    with pytest.raises(TrueOpenError, match=f"{words}.*Nothing was billed"):
        run(image_answer())
    assert gateway.count("POST", IMAGES) == 0


# ---------- errors ----------


@pytest.mark.parametrize(
    "status, code, expected",
    [
        (401, "invalid_api_key", ["API key", "https://platform.trueopen.ai/keys"]),
        (402, "insufficient_quota", ["too low for this image", "https://platform.trueopen.ai/billing"]),
        (402, "credit_limit_exceeded", ["credit left", "this image", "settle your balance", "support@trueopen.ai"]),
        (402, "trial_credit_not_allowed", ["trial", "image model", "https://platform.trueopen.ai/billing"]),
        (403, "account_disabled", ["disabled", "support@trueopen.ai"]),
        (400, "content_policy", ["content policy", "same request", "server says no"]),
        (451, "invalid_request", ["content policy", "same request"]),  # refused by the check of the finished image
        (400, "invalid_parameter", ["server says no"]),
        (404, "model_not_found", ["image model", "/v1/models?modality=image"]),
        (503, "service_unavailable", ["image generation is temporarily unavailable"]),
        (502, "upstream_error", ["server says no", "later"]),
        (504, "upstream_timeout", ["image took too long"]),
        (504, "request_timeout", ["image took too long"]),
        (500, "internal_error", ["server says no", "later", "support@trueopen.ai"]),
    ],
)
def test_errors_are_explained_and_not_retried(gateway, run, status, code, expected):
    with pytest.raises(TrueOpenError) as e:
        run(error(status, code, x_request_id="req_42"))
    message = str(e.value)
    assert all(words in message for words in [*expected, code, f"HTTP {status}", "req_42", "Nothing was billed"])
    assert "video" not in message and KEY not in message
    assert gateway.count("POST", IMAGES) == 1


@pytest.mark.parametrize("code, words", [("rate_limit_exceeded", "rate limit"), ("capacity_exceeded", "capacity")])
def test_429_waits_for_retry_after_then_succeeds(gateway, run, code, words):
    seen, times = [], []
    run(lambda: times.append(time.monotonic()) or error(429, code, retry_after="1"), lambda: times.append(time.monotonic()) or image_answer(), status=seen.append)
    assert len(times) == gateway.count("POST", IMAGES) == 2 and times[1] - times[0] >= 1
    assert any(words in text.lower() for text in seen)


def test_429_is_not_repeated_every_second(gateway, run, monkeypatch):
    # every refusal leaves a line on the usage page, and the gateway asks for only 1 or 2 seconds
    monkeypatch.setattr(image_module, "MIN_RETRY_WAIT", 1.5)
    times = []
    run(lambda: times.append(time.monotonic()) or error(429, "capacity_exceeded", retry_after="1"), lambda: times.append(time.monotonic()) or image_answer())
    assert times[1] - times[0] >= 1.5


def test_429_gives_up_in_the_end(run, monkeypatch):
    monkeypatch.setattr(client_module, "MAX_RETRY_WAIT", 0)
    with pytest.raises(TrueOpenError, match="at capacity.*Nothing was billed"):
        run(error(429, "capacity_exceeded", retry_after="1"))


@pytest.mark.parametrize("answer", ["drop", (502, {"content-type": "text/html"}, b"<html>"), (504, {}, b""), (200, {"content-type": "text/html"}, b"<html>")])
def test_a_lost_answer_is_not_repeated_and_warns_about_billing(gateway, run, answer):
    with pytest.raises(TrueOpenError) as e:
        run(answer)
    assert "may have been made and billed" in str(e.value) and "https://platform.trueopen.ai/usage" in str(e.value)
    assert "othing was billed" not in str(e.value)
    assert gateway.count("POST", IMAGES) == 1


def test_no_answer_in_time(run, monkeypatch):
    monkeypatch.setattr(image_module, "ANSWER_TIMEOUT", 0.3)
    with pytest.raises(TrueOpenError, match="may have been made and billed"):
        run(lambda: time.sleep(1) or image_answer())


def test_a_server_that_cannot_be_reached_costs_nothing():
    with socket.create_server(("127.0.0.1", 0)) as unused:
        port = unused.getsockname()[1]
    client = ImageClient(KEY, lambda: False, lambda text: None, base_url=f"http://127.0.0.1:{port}")
    with pytest.raises(TrueOpenError, match="Could not reach TrueOpen.*Nothing was billed"):
        client._create({"prompt": "x"})


def test_redirects_are_not_followed(gateway, run):
    with pytest.raises(TrueOpenError, match="redirect"):
        run((307, {"location": gateway.url + "/elsewhere"}, b""))
    assert gateway.count("POST", "/elsewhere") == 0


@pytest.mark.parametrize(
    "answer",
    [
        image_answer(b"not an image", x_request_id="req_42"),
        image_answer(b"\x89PNG\r\n\x1a\n" + bytes(40), x_request_id="req_42"),
        (200, {"content-type": "application/json", "x-request-id": "req_42"}, b'{"data": []}'),
        (200, {"content-type": "application/json", "x-request-id": "req_42"}, b'{"data": [{"b64_json": null}]}'),
        (200, {**image_answer()[1], "x-request-id": "req_42", "x-truncate": "40"}, image_answer()[2]),  # the connection broke
    ],
)
def test_an_unusable_image_was_billed(run, answer):
    with pytest.raises(TrueOpenError) as e:
        run(answer)
    assert "was billed" in str(e.value) and "support@trueopen.ai" in str(e.value) and "req_42" in str(e.value)


def test_the_content_type_does_not_matter_when_the_image_is_there(run):
    assert run((200, {"content-type": "Application/JSON"}, image_answer()[2])).size == (64, 48)
    assert run((200, {}, image_answer()[2])).size == (64, 48)


def test_the_request_does_not_keep_comfyui_from_exiting(run):
    seen = []
    run(lambda: seen.extend(t.daemon for t in threading.enumerate() if t.name == "TrueOpen image") or image_answer())
    assert seen == [True]


def test_an_image_is_kept_when_only_the_end_of_the_answer_is_lost(run):
    status, headers, data = image_answer()
    chunked = b"%x\r\n%s\r\n" % (len(data), data)  # the closing chunk is missing
    assert run((status, {**headers, "transfer-encoding": "chunked"}, chunked)).size == (64, 48)


def test_a_download_that_stalls_is_given_up(gateway, run, monkeypatch):
    monkeypatch.setattr(image_module, "STALL_TIMEOUT", 0.3)

    def answer():
        gateway.connection.sendall(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 100\r\n\r\n{")
        time.sleep(3)
        return "drop"

    started = time.monotonic()
    with pytest.raises(TrueOpenError, match="did not arrive complete. It was billed"):
        run(answer)
    assert time.monotonic() - started < 2


def test_a_slow_download_that_keeps_going_is_not_given_up(gateway, run, monkeypatch):
    monkeypatch.setattr(image_module, "STALL_TIMEOUT", 0.5)
    _, headers, data = image_answer()

    def answer():
        head = "".join(f"{k}: {v}\r\n" for k, v in {**headers, "content-length": len(data)}.items())
        gateway.connection.sendall(f"HTTP/1.1 200 OK\r\n{head}\r\n".encode())
        step = len(data) // 15 + 1
        for start in range(0, len(data), step):
            time.sleep(0.1)
            gateway.connection.sendall(data[start : start + step])
        return "drop"

    assert run(answer).size == (64, 48)


def test_the_key_is_never_shown_even_if_the_server_repeats_it(gateway, run, caplog):
    caplog.set_level("INFO", "TrueOpen")
    gateway.on("GET", MODELS, image_models(f"illustrious-{KEY}"))
    with pytest.raises(TrueOpenError) as e:
        run(image_answer(b"not an image", x_request_id=KEY))
    assert KEY not in str(e.value) and KEY not in caplog.text and "***" in caplog.text


def test_the_key_is_never_shown(run):
    with pytest.raises(TrueOpenError) as e:
        run(error(400, "invalid_parameter", f"bad header Bearer {KEY}"))
    assert KEY not in str(e.value) and "***" in str(e.value)


# ---------- cancel ----------


def test_cancel_closes_the_connection(gateway, run):
    """The gateway refunds an image when its connection closes before it is finished."""
    pressed, closed = threading.Event(), threading.Event()

    def render():
        pressed.set()
        if select.select([gateway.connection], [], [], 5)[0] and gateway.connection.recv(1, socket.MSG_PEEK) == b"":
            closed.set()
        return "drop"

    started = time.monotonic()
    with pytest.raises(Cancelled):
        run(render, interrupted=pressed.is_set)
    assert closed.wait(2) and time.monotonic() - started < 3


def test_cancel_before_the_request(gateway, run):
    with pytest.raises(Cancelled):
        run(image_answer(), interrupted=lambda: True)
    assert gateway.count("POST", IMAGES) == 0


def test_cancel_while_looking_up_the_model(gateway, run):
    pressed = threading.Event()
    gateway.on("GET", MODELS, lambda: pressed.set() or time.sleep(3) or "drop")
    started = time.monotonic()
    with pytest.raises(Cancelled):
        run(image_answer(), interrupted=pressed.is_set)
    assert time.monotonic() - started < 2 and gateway.count("POST", IMAGES) == 0


def test_cancel_while_an_error_is_arriving(gateway, run):
    pressed = threading.Event()

    def answer():
        gateway.connection.sendall(b"HTTP/1.1 503 Service Unavailable\r\ncontent-length: 100\r\n\r\n{")
        pressed.set()
        time.sleep(3)
        return "drop"

    started = time.monotonic()
    with pytest.raises(Cancelled):
        run(answer, interrupted=pressed.is_set)
    assert time.monotonic() - started < 2


def test_cancel_while_waiting_for_a_slot(gateway, run):
    pressed = threading.Event()
    with pytest.raises(Cancelled):
        run(lambda: pressed.set() or error(429, "capacity_exceeded", retry_after="30"), interrupted=pressed.is_set)
    assert gateway.count("POST", IMAGES) == 1


def test_an_image_that_is_already_arriving_is_kept(gateway, run, caplog):
    # once the answer has started, the image is paid for
    pressed = threading.Event()
    status, headers, data = image_answer()

    def answer():
        connection = gateway.connection
        head = "".join(f"{k}: {v}\r\n" for k, v in {**headers, "content-length": len(data)}.items())
        connection.sendall(f"HTTP/1.1 200 OK\r\n{head}\r\n".encode() + data[:20])
        time.sleep(0.3)
        pressed.set()
        time.sleep(0.6)
        connection.sendall(data[20:])
        return "drop"

    assert run(answer, interrupted=pressed.is_set).size == (64, 48)
    assert "run the workflow again now" in caplog.text


# ---------- proxy and certificates ----------


@pytest.mark.parametrize("scheme", ["http://", ""])  # requests accepts an address without a scheme, so users have them
def test_the_system_proxy_is_used(gateway, run, monkeypatch, scheme):
    seen = []

    def serve():
        while True:
            try:
                connection, _ = proxy.accept()
            except OSError:
                return
            seen.append(connection.recv(65536).split(b"\r\n")[0].decode())
            connection.sendall(b"HTTP/1.1 407 Proxy Authentication Required\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
            connection.close()

    proxy = socket.create_server(("127.0.0.1", 0))
    threading.Thread(target=serve, daemon=True).start()

    def then_use_the_proxy():
        monkeypatch.setenv("http_proxy", f"{scheme}127.0.0.1:{proxy.getsockname()[1]}")
        return image_models("onomaai/illustrious-xl-2.0")

    gateway.on("GET", MODELS, then_use_the_proxy)
    with pytest.raises(TrueOpenError, match="HTTP 407"):
        run(image_answer())
    proxy.close()
    assert seen == [f"POST {gateway.url}{IMAGES} HTTP/1.1"]
    assert gateway.count("POST", IMAGES) == 0


def test_a_proxy_that_never_answers_does_not_hang(monkeypatch):
    monkeypatch.setattr(image_module, "CONNECT_TIMEOUT", 0.5)
    with socket.create_server(("127.0.0.1", 0)) as silent:
        monkeypatch.setenv("https_proxy", f"http://127.0.0.1:{silent.getsockname()[1]}")
        client = ImageClient(KEY, lambda: False, lambda text: None, base_url="https://trueopen.invalid")
        started = time.monotonic()
        with pytest.raises(TrueOpenError, match="Could not reach TrueOpen.*Nothing was billed"):
            client._create({"prompt": "x"})
        assert time.monotonic() - started < 3


def test_missing_certificates_are_explained(run, monkeypatch, tmp_path):
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(tmp_path / "missing.pem"))
    with pytest.raises(TrueOpenError, match="missing.pem.*REQUESTS_CA_BUNDLE.*Nothing was billed"):
        run(image_answer())


@pytest.mark.parametrize("answer", [b"", b"HTTP/1.1 407 Proxy Authentication Required\r\n\r\n"])
def test_a_proxy_that_refuses_costs_nothing(monkeypatch, answer):
    def serve():
        connection, _ = proxy.accept()
        connection.recv(65536)
        connection.sendall(answer)
        connection.close()

    with socket.create_server(("127.0.0.1", 0)) as proxy:
        threading.Thread(target=serve, daemon=True).start()
        monkeypatch.setenv("https_proxy", f"http://127.0.0.1:{proxy.getsockname()[1]}")
        client = ImageClient(KEY, lambda: False, lambda text: None, base_url="https://trueopen.invalid")
        with pytest.raises(TrueOpenError, match="Could not reach TrueOpen.*Nothing was billed"):
            client._create({"prompt": "x"})


@pytest.mark.parametrize("address", ["http://user:secret@127.0.0.1:99999", "http://user:secret@127.0.0.1:port", "http://"])
def test_a_wrong_proxy_address_is_explained_without_its_password(gateway, run, monkeypatch, address):
    monkeypatch.setenv("http_proxy", address)
    with pytest.raises(TrueOpenError, match="proxy address is not valid.*Nothing was billed") as e:
        run(image_answer())
    assert "secret" not in str(e.value) and gateway.requests == []


def test_an_unsupported_proxy_is_explained(gateway, run, monkeypatch):
    def then_use_the_proxy():
        monkeypatch.setenv("http_proxy", "socks5://127.0.0.1:1")
        return image_models("onomaai/illustrious-xl-2.0")

    gateway.on("GET", MODELS, then_use_the_proxy)
    with pytest.raises(TrueOpenError, match="Could not reach TrueOpen.*proxy.*Nothing was billed"):
        run(image_answer())


@pytest.fixture
def tls(tmp_path):
    """A listening socket, the context for its TLS connections, and its certificate. Needs the openssl command."""
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost",
         "-keyout", tmp_path / "key.pem", "-out", tmp_path / "cert.pem", "-days", "1"],
        check=True, capture_output=True,
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(tmp_path / "cert.pem", tmp_path / "key.pem")
    with socket.create_server(("127.0.0.1", 0)) as server:
        yield server, context, str(tmp_path / "cert.pem")


def test_a_server_with_an_unknown_certificate_is_refused(tls):
    server, context, _ = tls

    def serve():
        with contextlib.suppress(OSError):
            context.wrap_socket(server.accept()[0], server_side=True)

    threading.Thread(target=serve, daemon=True).start()
    client = ImageClient(KEY, lambda: False, lambda text: None, base_url=f"https://localhost:{server.getsockname()[1]}")
    with pytest.raises(TrueOpenError, match="Could not reach TrueOpen.*Nothing was billed"):
        client._create({"prompt": "x"})


def relay(server, port):
    """A proxy for one HTTPS connection."""
    client, _ = server.accept()
    client.recv(65536)
    client.sendall(b"HTTP/1.1 200 OK\r\n\r\n")
    with client, socket.create_connection(("127.0.0.1", port)) as target, contextlib.suppress(OSError):
        while True:
            for source in select.select([client, target], [], [])[0]:
                data = source.recv(65536)
                if not data:
                    return
                (target if source is client else client).sendall(data)


@pytest.mark.parametrize("through_proxy", [False, True])
def test_cancel_closes_a_tls_connection_at_once(tls, monkeypatch, through_proxy):
    """nginx does not answer the TLS goodbye while it waits for the gateway; it only notices that the TCP connection is closed."""
    server, context, certificate = tls
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", certificate)
    pressed, closed = threading.Event(), threading.Event()

    def serve():
        connection = context.wrap_socket(server.accept()[0], server_side=True)
        connection.recv(65536)
        pressed.set()
        with contextlib.suppress(ConnectionResetError):
            while socket.socket.recv(connection, 65536):  # reads below TLS
                pass
        closed.set()

    threading.Thread(target=serve, daemon=True).start()
    if through_proxy:
        proxy = socket.create_server(("127.0.0.1", 0))
        monkeypatch.setenv("https_proxy", f"http://127.0.0.1:{proxy.getsockname()[1]}")
        threading.Thread(target=relay, args=(proxy, server.getsockname()[1]), daemon=True).start()
    client = ImageClient(KEY, pressed.is_set, lambda text: None, base_url=f"https://localhost:{server.getsockname()[1]}")
    gc.disable()  # collecting the abandoned connection would close it too, but only some time later
    try:
        with pytest.raises(Cancelled):
            client._create({"prompt": "x"})
        assert closed.wait(2)
    finally:
        gc.enable()
