"""Turns gateway error codes into messages that say what happened and what to do next."""

KEYS_URL = "https://platform.trueopen.ai/keys"
BILLING_URL = "https://platform.trueopen.ai/billing"
USAGE_URL = "https://platform.trueopen.ai/usage"
MODELS_URL = "https://llm.trueopen.ai/v1/models?modality=video"
SUPPORT = "support@trueopen.ai"


class TrueOpenError(Exception):
    """Shown to the user as is. Never contains the API key."""


# Keyed by the gateway's error code. The same codes appear in HTTP errors and in a failed job's error_code.
MESSAGES = {
    "invalid_api_key": (
        "TrueOpen did not accept the API key. Check TRUEOPEN_API_KEY or config.json, "
        f"or create a new key at {KEYS_URL}. Restart ComfyUI after changing the environment variable."
    ),
    "insufficient_quota": f"Your TrueOpen balance is too low for this video. Top up at {BILLING_URL}, then run the workflow again.",
    "trial_credit_not_allowed": f"Trial credit cannot be used for this video model. Add paid balance at {BILLING_URL}, then run the workflow again.",
    "account_disabled": f"This TrueOpen account is disabled. Contact {SUPPORT}.",
    "content_policy": "The prompt or image was refused by the TrueOpen content policy. Change it before running again; the same request will be refused every time.",
    "invalid_parameter": "TrueOpen did not accept one of the inputs. Correct it and run the workflow again.",
    "model_not_found": (
        "This video model is not available to your API key. Check which models the key may use at "
        f"{KEYS_URL} and which models are online at {MODELS_URL}, then update this node if the model was renamed."
    ),
    "request_too_large": "The input image is too large to upload. Use an image of at most 10 MB and 2048 px on the long side.",
    "rate_limit_exceeded": "You reached the TrueOpen rate limit for this key or account (requests per minute, or videos running at the same time). Wait for your other videos to finish, then run the workflow again.",
    "capacity_exceeded": "TrueOpen is at capacity right now; this is not a limit on your account. Run the workflow again in a few minutes.",
    "service_unavailable": "TrueOpen video generation is temporarily unavailable. Run the workflow again in a few minutes.",
    "gateway_shutdown": "The TrueOpen server restarted and stopped this video. Run the workflow again.",
    "upstream_timeout": "The video took too long to render and was stopped. Run the workflow again.",
    "expired": "The video did not finish in time and was stopped. Run the workflow again in a few minutes.",
    "revoked": f"The video was stopped because the API key or account was disabled. Check your key at {KEYS_URL}.",
    "cancelled": "The video was cancelled.",
}
MESSAGES["hold_already_closed"] = MESSAGES["expired"]


def explain(code, detail=""):
    """The message for a known code, or a generic one that keeps the server's own words."""
    known = MESSAGES.get(code)
    if known is None:
        return f"TrueOpen could not complete the request: {detail or code or 'no details given'}."
    # These two are only actionable together with the server's explanation (which parameter, which rule).
    return f"{known} Server message: {detail}" if code in ("invalid_parameter", "content_policy") and detail else known


def clip_lost(job_id, reason):
    return TrueOpenError(
        f"{reason} The video was billed. TrueOpen keeps a finished clip for about 3 minutes and allows one download, "
        f"so it cannot be fetched again. Contact {SUPPORT} with job ID {job_id}."
    )
