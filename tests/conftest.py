import base64
import importlib.util
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

# The repository folder name is not a valid module name, so load the inner package directly.
spec = importlib.util.spec_from_file_location(
    "trueopen", ROOT / "trueopen" / "__init__.py", submodule_search_locations=[str(ROOT / "trueopen")]
)
sys.modules["trueopen"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules["trueopen"])

KEY = "sk-tollm-test-0123456789"


def _names(headers):
    return {name.replace("_", "-"): value for name, value in headers.items()}


def error(status, code, message="server says no", param=None, **headers):
    body = {"error": {"message": message, "type": "x", "param": param, "code": code}}
    return status, {"content-type": "application/json", **_names(headers)}, json.dumps(body).encode()


def job(status, **extra):
    view = {
        "id": "vid_abc123",
        "object": "video.job",
        "model": "wan-ai/wan2.2-i2v-a14b",
        "status": status,
        "created_at": 1000,
        "expires_at": 1510,
        "estimated_seconds": 5,
        "estimated_cost_micro_usd": "180000",
        **extra,
    }
    return (202 if status == "queued" else 200), {"content-type": "application/json"}, json.dumps(view).encode()


def clip(data=b"\x00\x00\x00\x18ftypmp42clip-bytes", **headers):
    return 200, {"content-type": "video/mp4", **_names(headers)}, data


def image_models(*ids):
    models = [{"id": i, "modality": "image", "billing_unit": "image", "unit_price_usd": "0.02"} for i in ids]
    return 200, {"content-type": "application/json"}, json.dumps({"data": models}).encode()


def png(size=(64, 48), color=(255, 0, 0)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "png")
    return buffer.getvalue()


def image_answer(data=None, **headers):
    encoded = base64.b64encode(png() if data is None else data).decode()
    return 200, {"content-type": "application/json", **_names(headers)}, json.dumps({"created": 1, "data": [{"b64_json": encoded}]}).encode()


class Gateway:
    """Scripted stand-in for the API: each route plays its responses in order and repeats the last one."""

    def __init__(self):
        self.routes = {}
        self.requests = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def handle_any(self):
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                gateway.requests.append((self.command, self.path, dict(self.headers), body))
                gateway.connection = self.connection
                script = gateway.routes[(self.command, self.path)]
                response = script.pop(0) if len(script) > 1 else script[0]
                if callable(response):
                    response = response()
                if response == "drop":
                    self.close_connection = True
                    return
                status, headers, data = response
                truncate = headers.get("x-truncate")
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                if "transfer-encoding" in headers:
                    self.close_connection = True  # the body is sent as it is, without the final chunk
                else:
                    self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data[: int(truncate)] if truncate else data)
                if truncate:
                    self.close_connection = True

            do_GET = do_POST = do_HEAD = handle_any

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def on(self, method, path, *responses):
        self.routes[(method, path)] = list(responses)

    def count(self, method, path):
        return sum(1 for m, p, *_ in self.requests if (m, p) == (method, path))


@pytest.fixture
def gateway():
    g = Gateway()
    yield g
    g.server.shutdown()
    g.server.server_close()
