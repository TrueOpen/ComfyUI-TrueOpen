"""TrueOpen image API: one request that stays open until the image is ready. Independent of ComfyUI.

The gateway refunds an image when the connection closes before the image is finished, so cancel has to close the
connection. A blocking call in requests cannot be stopped from outside; aiohttp can.
"""

import asyncio
import base64
import io
import json
import os
import ssl
import threading
import time
from concurrent.futures import Future
from urllib.parse import urlsplit

import aiohttp
import requests
from PIL import Image

from . import client
from .client import Cancelled, Client, ConnectionFailed, log
from .errors import NO_IMAGE_MODEL, SUPPORT, USAGE_URL, TrueOpenError, explain

# The gateway stops an image after 90 s; the rest is time in the queue.
ANSWER_TIMEOUT = 180
# Includes finding the address, and a proxy that has to connect first.
CONNECT_TIMEOUT = 30
# Longest pause between two parts of an answer.
STALL_TIMEOUT = 30
# The gateway may ask for a pause of only a second, but every refused request adds a line to the usage page.
MIN_RETRY_WAIT = 5


class _Connector(aiohttp.TCPConnector):
    """Can drop its connection at once.

    Closing a TLS connection the normal way waits for the server to say goodbye. nginx does not do that while it waits for
    the gateway, so the connection would stay open, and the image would be finished and billed.
    """

    transport = None  # stays None until the connection to TrueOpen is ready, so until then nothing has been sent

    async def connect(self, *args, **kwargs):
        connection = await super().connect(*args, **kwargs)
        self.transport = connection.transport
        return connection

    def drop(self):
        if self.transport:
            self.transport.abort()


class ImageClient(Client):
    item = "image"

    def generate(self, fields):
        """Create one image and return it as a PIL image."""
        self._show_status("Creating image")
        try:
            model = self._find_model()
        except TrueOpenError as e:
            raise TrueOpenError(f"{e} Nothing was billed.") from None
        return self._create({**fields, "model": model})

    def _find_model(self):
        status, headers, body = self._send("GET", "/v1/models?modality=image", 30)
        if status != 200:
            raise self._api_error(status, headers, body)
        try:
            models = json.loads(body)["data"] or []
            model = next((m for m in models if "illustrious" in m["id"].lower()), None)
        except (ValueError, TypeError, KeyError, AttributeError):
            raise ConnectionFailed("unreadable answer", sent=True) from None
        if not models:
            raise TrueOpenError(NO_IMAGE_MODEL)
        if model is None:
            raise TrueOpenError(explain("model_not_found", item=self.item))
        log.info("[TrueOpen] Creating an image with %s", self._hide_key(f"{model['id']}, price ${model.get('unit_price_usd')}"))
        return model["id"]

    def _create(self, payload):
        give_up_at = time.monotonic() + client.MAX_RETRY_WAIT
        while True:
            try:
                status, headers, body = self._send("POST", "/v1/images/generations", ANSWER_TIMEOUT, payload)
            except ConnectionFailed as e:
                raise TrueOpenError(_unknown_outcome("the connection was lost") if e.sent else f"{e} Nothing was billed.") from None
            if status == 200:
                image = self._decode(headers, body)
                if self._interrupted():
                    log.warning("[TrueOpen] The image was finished and billed before the cancel. To save it, run the workflow again now, without changes.")
                return image
            error = self._api_error(status, headers, body)
            if status == 429:
                self._wait_for_slot(error, give_up_at, MIN_RETRY_WAIT)
            # Without an error code the answer came from something in between, such as a proxy.
            elif error.code is None and status >= 500:
                raise TrueOpenError(_unknown_outcome(f"HTTP {status}"))
            else:
                raise TrueOpenError(f"{error} Nothing was billed.")

    def _decode(self, headers, body):
        try:
            image = Image.open(io.BytesIO(base64.b64decode(json.loads(body)["data"][0]["b64_json"])))
            return image.convert("RGB")
        except (ValueError, TypeError, LookupError, OSError, SyntaxError):
            # Anything but JSON came from something in between, such as a proxy.
            if "json" not in headers.get("content-type", "").lower():
                raise TrueOpenError(_unknown_outcome("the server sent an unexpected answer")) from None
            request_id = self._hide_key(headers.get("x-request-id", "unknown"))
            raise TrueOpenError(
                f"The finished image did not arrive complete. It was billed. Contact {SUPPORT} with request ID {request_id}."
            ) from None

    # ---------- HTTP ----------

    def _send(self, method, path, timeout, payload=None):
        """Send one request and return (status, headers, body). Pressing cancel closes the connection."""
        if self._interrupted():
            raise Cancelled
        result = Future()

        def run():
            try:
                result.set_result(asyncio.run(self._exchange(method, path, timeout, payload)))
            except BaseException as e:
                result.set_exception(e)

        # ComfyUI already runs an event loop in this thread, so the request gets a thread of its own. A daemon thread
        # does not keep ComfyUI from exiting; the connection then closes and the image is refunded.
        threading.Thread(target=run, name="TrueOpen image", daemon=True).start()
        return result.result()

    async def _exchange(self, method, path, timeout, payload):
        url = self._base_url + path
        # The same proxy and certificate settings as requests uses for videos.
        settings = self._session.merge_environment_settings(url, {}, None, None, None)
        proxy = requests.utils.select_proxy(url, settings["proxies"])
        if proxy:
            try:
                proxy = requests.utils.prepend_scheme_if_needed(proxy, "http")
                if not urlsplit(proxy).hostname:
                    raise ValueError
            except ValueError:
                # The address is not shown, because it can contain a password.
                raise ConnectionFailed("the proxy address is not valid", sent=False) from None
        bundle = requests.certs.where() if settings["verify"] is True else settings["verify"]
        try:
            certificates = ssl.create_default_context(**{"capath" if os.path.isdir(bundle) else "cafile": bundle})
        except OSError:
            raise TrueOpenError(f"Cannot read the certificates in {bundle}. Check REQUESTS_CA_BUNDLE and CURL_CA_BUNDLE.") from None
        headers = {"Authorization": f"Bearer {self._key}", "User-Agent": self._session.headers["User-Agent"]}
        answer, body, last_data = None, bytearray(), 0

        async def talk():
            nonlocal answer, last_data
            async with session.request(method, url, json=payload, headers=headers, proxy=proxy, allow_redirects=False) as answer:
                last_data = time.monotonic()
                try:
                    while data := await answer.content.readany():
                        body.extend(data)
                        last_data = time.monotonic()
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass  # what did arrive may still be complete

        limits = aiohttp.ClientTimeout(total=None, connect=CONNECT_TIMEOUT, sock_read=timeout)
        connector = _Connector(ssl=certificates)
        async with aiohttp.ClientSession(connector=connector, timeout=limits) as session:
            request = asyncio.ensure_future(talk())
            while not request.done():
                await asyncio.wait({request}, timeout=0.25)
                # A finished image is paid for, so once it is arriving, cancel does not stop it.
                arriving = payload and answer is not None and answer.status == 200
                if self._interrupted() and not arriving and not request.done():
                    connector.drop()
                    request.cancel()
                    await asyncio.wait({request})
                    raise Cancelled
                if answer is not None and time.monotonic() - last_data > STALL_TIMEOUT:
                    connector.drop()
            try:
                request.result()
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                raise ConnectionFailed(type(e).__name__, sent=connector.transport is not None) from None
            finally:
                connector.drop()
        return answer.status, answer.headers, bytes(body)


def _unknown_outcome(reason):
    return (
        f"TrueOpen did not confirm the request ({reason}), so the image may have been made and billed. It was not sent again, "
        f"to avoid paying twice. Check {USAGE_URL} before running the workflow again. If it was billed, contact {SUPPORT}."
    )
