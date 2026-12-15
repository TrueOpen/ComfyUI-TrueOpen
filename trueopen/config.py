"""Finds the API key. It is never a node input: ComfyUI saves inputs into workflows and output metadata."""

import json
import os
import re
from pathlib import Path

from .errors import KEYS_URL, TrueOpenError

ENV_VAR = "TRUEOPEN_API_KEY"
CONFIG_FILE = Path(__file__).resolve().parent.parent / "config.json"


def load_api_key():
    key = os.environ.get(ENV_VAR, "").strip() or _key_from_file()
    if not key:
        raise TrueOpenError(
            f"No TrueOpen API key found. Set the {ENV_VAR} environment variable and restart ComfyUI, or put the key in "
            f"{CONFIG_FILE} (copy config.example.json). Create a key at {KEYS_URL}."
        )
    # Anything else cannot be sent in a header, and requests would quote the key in its own error message.
    if not re.fullmatch(r"[!-~]+", key):
        raise TrueOpenError("The TrueOpen API key contains spaces, quotes or other invalid characters. Copy it again without them.")
    return key


def _key_from_file():
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return ""
    except (OSError, ValueError) as e:
        problem = "is not valid JSON" if isinstance(e, ValueError) else "cannot be read"
        raise TrueOpenError(f"{CONFIG_FILE} {problem}. Compare it with config.example.json.") from None
    key = data.get("api_key") if isinstance(data, dict) else None
    return key.strip() if isinstance(key, str) else ""
