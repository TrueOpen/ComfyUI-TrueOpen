"""Turns gateway error codes into messages that say what happened and what to do next."""

KEYS_URL = "https://platform.trueopen.ai/keys"
BILLING_URL = "https://platform.trueopen.ai/billing"
USAGE_URL = "https://platform.trueopen.ai/usage"
MODELS_URL = "https://llm.trueopen.ai/v1/models?modality={item}"
SUPPORT = "support@trueopen.ai"

# The list is also empty when the key may only use video models.
NO_IMAGE_MODEL = (
    f"TrueOpen lists no image model for your API key. Check which models the key may use at {KEYS_URL}. "
    f"If {MODELS_URL.format(item='image')} is empty in a browser too, image generation is not available at the moment."
)


class TrueOpenError(Exception):
    """Shown to the user as is. Never contains the API key."""


# Keyed by the gateway's error code. The same codes appear in HTTP errors and in a failed job's error_code.
# {item} is "video" or "image".
MESSAGES = {
    "invalid_api_key": (
        "TrueOpen did not accept the API key. Check TRUEOPEN_API_KEY or config.json, "
        f"or create a new key at {KEYS_URL}. Restart ComfyUI after changing the environment variable."
    ),
    "insufficient_quota": f"Your TrueOpen balance is too low for this {{item}}. Top up at {BILLING_URL}, then run the workflow again.",
    # Only accounts billed monthly get this. The gateway also sends it when some credit is left, but not enough for this request.
    "credit_limit_exceeded": (
        "The credit left on your TrueOpen account does not cover this {item}, counting your other requests in progress. "
        f"Contact {SUPPORT} to settle your balance, then run the workflow again."
    ),
    "trial_credit_not_allowed": f"Trial credit cannot be used for this {{item}} model. Add paid balance at {BILLING_URL}, then run the workflow again.",
    "account_disabled": f"This TrueOpen account is disabled. Contact {SUPPORT}.",
    "content_policy": "The prompt or image was refused by the TrueOpen content policy. Change it before running again; the same request will be refused every time.",
    "invalid_parameter": "TrueOpen did not accept one of the inputs. Correct it and run the workflow again.",
    "model_not_found": (
        "This {item} model is not available to your API key. Check which models the key may use at "
        f"{KEYS_URL} and which models are online at {MODELS_URL}, then update this node if the model was renamed."
    ),
    "request_too_large": "The input image is too large to upload. Use a smaller one. TrueOpen accepts at most 10 MB and 2048 px on the long side.",
    "rate_limit_exceeded": "You reached the TrueOpen rate limit for this key or account (requests per minute, or {item}s running at the same time). Wait for your other {item}s to finish, then run the workflow again.",
    "capacity_exceeded": "TrueOpen is at capacity right now; this is not a limit on your account. Run the workflow again in a few minutes.",
    "trial_video_limit_exceeded": f"This is a limit of free trial accounts. Wait, or top up at {BILLING_URL} to lift it, then run the workflow again.",
    "service_unavailable": "TrueOpen {item} generation is temporarily unavailable. Run the workflow again in a few minutes.",
    "buffer_full": "TrueOpen had no room to keep the finished {item}. Run the workflow again in a few minutes.",
    "gateway_shutdown": "The TrueOpen server restarted and stopped this {item}. Run the workflow again.",
    "upstream_timeout": "The {item} took too long to render and was stopped. Run the workflow again.",
    "expired": "The {item} did not finish in time and was stopped. Run the workflow again in a few minutes.",
    "revoked": f"The {{item}} was stopped because the API key or account was disabled. Check your key at {KEYS_URL}.",
    "cancelled": "The {item} was cancelled.",
}
MESSAGES["hold_already_closed"] = MESSAGES["expired"]
MESSAGES["request_timeout"] = MESSAGES["upstream_timeout"]


def explain(code, detail="", item="video"):
    """The message for a known code, or a generic one that keeps the server's own words."""
    known = MESSAGES.get(code)
    if known is None:
        reason = str(detail or code or "no details given").rstrip(".")
        return f"Something went wrong at TrueOpen: {reason}. Run the workflow again later; if it keeps failing, contact {SUPPORT}."
    known = known.format(item=item)
    # These are only actionable together with the server's explanation (which parameter, which rule, which limit).
    needs_detail = ("invalid_parameter", "content_policy", "request_too_large", "trial_video_limit_exceeded")
    return f"{known} Server message: {detail}" if code in needs_detail and detail else known


def clip_lost(job_id, reason):
    return TrueOpenError(f"{reason} The video was billed. Contact {SUPPORT} with job ID {job_id}.")
