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
import time
from concurrent.futures import ThreadPoolExecutor

import aiohttp
import requests
from PIL import Image

from . import client
from .client import ApiError, Cancelled, Client, ConnectionFailed, log
from .errors import SUPPORT, TrueOpenError, explain

# The gateway stops an image after 90 s; the rest is time in the queue.
ANSWER_TIMEOUT = 180
# ValueError: the proxy address is not valid, or of a kind that is not supported.
NEVER_SENT = (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError, aiohttp.ClientHttpProxyError, ValueError)
# The gateway may ask for a pause of only a second, but every refused request adds a line to the usage page.
MIN_RETRY_WAIT = 5


class ImageClient(Client):
    item = "image"

    def generate(self, fields):
        """Create one image and return it as a PIL image."""
        self._show_status("Creating image")
        return self._create({**fields, "model": self._find_model()})

    def _find_model(self):
        models = self._json("GET", "/v1/models?modality=image", timeout=(15, 30)).get("data") or []
        for model in models:
            if "illustrious" in model["id"].lower():
                log.info("[TrueOpen] Creating an image with %s, price $%s", model["id"], model.get("unit_price_usd"))
                return model["id"]
        raise TrueOpenError(explain("model_not_found", item=self.item))

    def _create(self, payload):
        give_up_at = time.monotonic() + client.MAX_RETRY_WAIT
        while True:
            if self._interrupted():
                raise Cancelled
            try:
                # ComfyUI already runs an event loop in this thread, so the request gets a thread of its own.
                with ThreadPoolExecutor(1) as pool:
                    status, headers, body = pool.submit(asyncio.run, self._post("/v1/images/generations", payload)).result()
            except ConnectionFailed as e:
                raise (self._unknown_outcome("the connection was lost") if e.sent else TrueOpenError(f"{e} Nothing was billed.")) from None
            if status == 200:
                return _decode(body, headers.get("x-request-id"))
            error = self._api_error(status, headers, body)
            if status == 429:
                self._wait_for_slot(error, give_up_at, MIN_RETRY_WAIT)
            # Without an error code the answer came from something in between, such as a proxy.
            elif error.code is None and status >= 500:
                raise self._unknown_outcome(f"HTTP {status}")
            else:
                raise TrueOpenError(f"{error} Nothing was billed.")

    async def _post(self, path, payload):
        url = self._base_url + path
        # The same proxy and certificate settings as requests uses for videos.
        settings = self._session.merge_environment_settings(url, {}, None, None, None)
        proxy = requests.utils.select_proxy(url, settings["proxies"])
        bundle = requests.certs.where() if settings["verify"] is True else settings["verify"]
        certificates = ssl.create_default_context(**{"capath" if os.path.isdir(bundle) else "cafile": bundle})
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=15, sock_read=ANSWER_TIMEOUT)
        headers = {"Authorization": f"Bearer {self._key}", "User-Agent": self._session.headers["User-Agent"]}
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=certificates), timeout=timeout) as session:
            request = asyncio.ensure_future(session.post(url, json=payload, headers=headers, proxy=proxy, allow_redirects=False))
            while not request.done():
                await asyncio.wait({request}, timeout=0.25)
                if self._interrupted() and not request.done():
                    request.cancel()
                    await asyncio.wait({request})
                    raise Cancelled
            try:
                response = request.result()
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                raise ConnectionFailed(type(e).__name__, sent=not isinstance(e, NEVER_SENT)) from None
            # A finished image is paid for, so from here on cancel does not stop it.
            async with response:
                try:
                    body = await response.read()
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    body = b""
                return response.status, response.headers, body


def _decode(body, request_id):
    try:
        image = Image.open(io.BytesIO(base64.b64decode(json.loads(body)["data"][0]["b64_json"])))
        return image.convert("RGB")
    except (ValueError, TypeError, LookupError, OSError, SyntaxError):
        raise TrueOpenError(
            f"The finished image did not arrive complete. It was billed. Contact {SUPPORT} with request ID {request_id or 'unknown'}."
        ) from None
