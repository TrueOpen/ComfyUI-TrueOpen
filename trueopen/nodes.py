import io
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import comfy.model_management
import folder_paths
from comfy_api.latest import InputImpl
from server import PromptServer

from .client import Cancelled, Client
from .config import load_api_key
from .errors import TrueOpenError
from .image_client import ImageClient

MODELS = {
    "480p": "wan-ai/wan2.2-i2v-a14b",
    "720p": "wan-ai/wan2.2-i2v-a14b-720p",
}
# TrueOpen accepts up to 1024 px per side, in steps of 64.
IMAGE_SIZES = ["1024x1024", "832x1024", "768x1024", "576x1024", "1024x832", "1024x768", "1024x576"]
MAX_IMAGE_EDGE = 2048
MAX_IMAGE_BYTES = 10 * 1024 * 1024
# The API reads the seed as a JavaScript number.
MAX_SEED = 2**53 - 1

log = logging.getLogger("TrueOpen")


class TrueOpenImageToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "First frame of the video. Up to 2048 px on the long side."}),
                "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "What should happen in the video."}),
                "negative_prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "What to avoid. Optional."}),
                "resolution": (list(MODELS), {"tooltip": "480p and 720p have different prices per second. A portrait image gives a portrait video."}),
                "duration_seconds": ("INT", {"default": 5, "min": 1, "max": 5, "tooltip": "Billed per second of video."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED, "control_after_generate": "fixed", "tooltip": "Every new seed creates and bills a new video."}),
            },
            "hidden": {"node_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "generate"
    CATEGORY = "TrueOpen"
    OUTPUT_NODE = True
    DESCRIPTION = "Creates a video from an image with the TrueOpen API and saves it to the output folder. Billed to your TrueOpen balance."

    def generate(self, image, prompt, negative_prompt, resolution, duration_seconds, seed, node_id=None):
        api_key = load_api_key()
        data, mime = encode_image(image)
        fields = {
            "model": MODELS[resolution],
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "duration_seconds": str(duration_seconds),
            "seed": str(seed),
        }
        client = Client(api_key, comfy.model_management.processing_interrupted, lambda text: show_status(text, node_id))
        try:
            path = client.generate(fields, data, mime, Path(folder_paths.get_output_directory()) / "trueopen")
        except Cancelled:
            stop_workflow()
        preview = {"filename": path.name, "subfolder": "trueopen", "type": "output"}
        return {"ui": {"images": [preview], "animated": (True,)}, "result": (InputImpl.VideoFromFile(str(path)),)}


class TrueOpenTextToImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "What to draw. Tags separated by commas work best."}),
                "negative_prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "What to avoid. Optional."}),
                "size": (IMAGE_SIZES, {"tooltip": "Width x height. Every size has the same price."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED, "control_after_generate": "fixed", "tooltip": "Every new seed creates and bills a new image."}),
            },
            "hidden": {"node_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    CATEGORY = "TrueOpen"
    DESCRIPTION = "Creates an image from text with the TrueOpen API. Connect Save Image to keep it. Billed to your TrueOpen balance."

    def generate(self, prompt, negative_prompt, size, seed, node_id=None):
        client = ImageClient(load_api_key(), comfy.model_management.processing_interrupted, lambda text: show_status(text, node_id))
        try:
            picture = client.generate({"prompt": prompt, "negative_prompt": negative_prompt, "size": size, "seed": seed})
        except Cancelled:
            stop_workflow()
        return (torch.from_numpy(np.array(picture, dtype=np.float32) / 255)[None],)


def drop_unknown_inputs(json_data):
    """Keep only the inputs that the video node defines, before ComfyUI looks for a cached result.

    After a run, the ComfyUI page sends its own video preview back as an input. ComfyUI would take that for a change,
    and make and bill the same video again. Anything malformed is left for ComfyUI to report.
    """
    known = {name for group in TrueOpenImageToVideo.INPUT_TYPES().values() for name in group}
    prompt = json_data.get("prompt") if isinstance(json_data, dict) else None
    for node in prompt.values() if isinstance(prompt, dict) else ():
        if isinstance(node, dict) and node.get("class_type") == "TrueOpenImageToVideo" and isinstance(node.get("inputs"), dict):
            node["inputs"] = {name: value for name, value in node["inputs"].items() if name in known}
    return json_data


def stop_workflow():
    comfy.model_management.interrupt_current_processing(False)
    raise comfy.model_management.InterruptProcessingException() from None


def encode_image(image):
    """Encode a ComfyUI IMAGE as PNG, or as JPEG when the PNG would exceed the upload limit."""
    if image.shape[0] != 1:
        raise TrueOpenError(f"Connect a single image. This input is a batch of {image.shape[0]} images.")
    height, width = image.shape[1:3]
    if max(width, height) > MAX_IMAGE_EDGE:
        raise TrueOpenError(
            f"The input image is {width}x{height}. TrueOpen accepts up to {MAX_IMAGE_EDGE} px on the long side. "
            "Add a resize node before this one. Nothing was billed."
        )
    pixels = (image[0, :, :, :3].cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
    picture = Image.fromarray(pixels)
    for image_format, options in (("png", {}), ("jpeg", {"quality": 95})):
        buffer = io.BytesIO()
        picture.save(buffer, image_format, **options)
        if buffer.tell() <= MAX_IMAGE_BYTES:
            return buffer.getvalue(), f"image/{image_format}"
    raise TrueOpenError("The input image is larger than 10 MB even as a JPEG. Add a resize node before this one. Nothing was billed.")


def show_status(text, node_id):
    if node_id is not None:
        PromptServer.instance.send_progress_text(text, node_id)
