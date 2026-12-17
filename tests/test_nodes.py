"""Needs ComfyUI: run with its Python and its folder on PYTHONPATH. Skipped otherwise."""

import io
import json
import time

import pytest
from conftest import KEY, ROOT, clip, image_answer, image_models, job

pytest.importorskip("comfy.model_management")
torch = pytest.importorskip("torch")

import comfy.model_management as model_management  # noqa: E402
import folder_paths  # noqa: E402
from PIL import Image  # noqa: E402

from trueopen import client as client_module  # noqa: E402
from trueopen import nodes  # noqa: E402
from trueopen.errors import TrueOpenError  # noqa: E402


def picture(width, height, channels=3):
    return torch.rand(1, height, width, channels)


@pytest.mark.parametrize(
    "node, expected",
    [
        (nodes.TrueOpenImageToVideo, ["image", "prompt", "negative_prompt", "resolution", "duration_seconds", "seed", "node_id"]),
        (nodes.TrueOpenTextToImage, ["prompt", "negative_prompt", "size", "seed", "node_id"]),
    ],
)
def test_key_is_not_an_input(node, expected):
    assert [name for group in node.INPUT_TYPES().values() for name in group] == expected


def test_example_workflow_matches_the_node():
    workflow = json.loads((ROOT / "example_workflows" / "image_to_video.json").read_text())
    values = next(n for n in workflow["nodes"] if n["type"] == "TrueOpenImageToVideo")["widgets_values"]
    prompt, negative_prompt, resolution, duration, seed, control = values
    assert prompt and resolution in nodes.MODELS and 1 <= duration <= 5 and seed == 0
    assert control == "fixed"  # running the example twice must not create a second video


def test_example_workflow_uses_the_picture_next_to_it():
    workflow = json.loads((ROOT / "example_workflows" / "image_to_video.json").read_text())
    name = next(n for n in workflow["nodes"] if n["type"] == "LoadImage")["widgets_values"][0]
    assert name == "image_to_video.jpg"  # ComfyUI also shows it as the thumbnail of the template
    with Image.open(ROOT / "example_workflows" / name) as picture:
        assert max(picture.size) <= nodes.MAX_IMAGE_EDGE
        assert not picture.getexif() and not picture.info.get("comment")


def test_example_image_workflow_matches_the_node():
    workflow = json.loads((ROOT / "example_workflows" / "text_to_image.json").read_text())
    values = next(n for n in workflow["nodes"] if n["type"] == "TrueOpenTextToImage")["widgets_values"]
    prompt, negative_prompt, size, seed, control = values
    assert prompt and negative_prompt and size in nodes.IMAGE_SIZES and seed == 0
    assert control == "fixed"


def test_image_sizes_are_accepted_by_the_gateway():
    for size in nodes.IMAGE_SIZES:
        width, height = map(int, size.split("x"))
        assert width % 64 == height % 64 == 0 and 256 <= min(width, height) and max(width, height) <= 1024


def test_image_is_sent_as_png():
    data, mime = nodes.encode_image(picture(64, 48))
    decoded = Image.open(io.BytesIO(data))
    assert (mime, decoded.format, decoded.size, decoded.mode) == ("image/png", "PNG", (64, 48), "RGB")


def test_transparency_is_dropped():
    data, _ = nodes.encode_image(picture(64, 48, channels=4))
    assert Image.open(io.BytesIO(data)).mode == "RGB"


def test_largest_image_is_accepted_and_falls_back_to_jpeg():
    data, mime = nodes.encode_image(picture(2048, 2048))  # noise: about 12 MB as PNG
    assert mime == "image/jpeg" and len(data) <= 10 * 1024 * 1024
    assert Image.open(io.BytesIO(data)).size == (2048, 2048)


@pytest.mark.parametrize("size", [(2049, 100), (100, 2049)])
def test_image_over_the_size_limit(size):
    with pytest.raises(TrueOpenError, match=f"{size[0]}x{size[1]}.*2048 px.*resize.*Nothing was billed"):
        nodes.encode_image(picture(*size))


def test_image_over_the_upload_limit(monkeypatch):
    monkeypatch.setattr(nodes, "MAX_IMAGE_BYTES", 100)
    with pytest.raises(TrueOpenError, match="10 MB.*resize"):
        nodes.encode_image(picture(64, 48))


def test_batch_is_refused():
    with pytest.raises(TrueOpenError, match="batch of 2"):
        nodes.encode_image(torch.rand(2, 8, 8, 3))


@pytest.fixture
def node(gateway, monkeypatch, tmp_path):
    monkeypatch.setenv("TRUEOPEN_API_KEY", KEY)
    monkeypatch.setattr(client_module, "POLL_INTERVAL", 0.01)
    monkeypatch.setattr(client_module.Client.__init__, "__defaults__", (gateway.url,))
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    gateway.on("POST", "/v1/videos", job("queued"))
    gateway.on("GET", "/v1/videos/vid_abc123", job("completed"))
    gateway.on("GET", "/v1/videos/vid_abc123/content", clip())
    gateway.on("POST", "/v1/videos/vid_abc123/cancel", job("cancelled"))
    return lambda resolution="480p", seconds=5: nodes.TrueOpenImageToVideo().generate(picture(64, 48), "a cat", "", resolution, seconds, 1)


@pytest.mark.parametrize("seconds", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("resolution, model", [("480p", b"wan-ai/wan2.2-i2v-a14b"), ("720p", b"wan-ai/wan2.2-i2v-a14b-720p")])
def test_one_job_with_the_chosen_tier_and_length(node, gateway, resolution, model, seconds):
    node(resolution, seconds)
    assert gateway.count("POST", "/v1/videos") == 1
    body = gateway.requests[0][3]
    assert b'name="model"\r\n\r\n%s\r\n' % model in body
    assert b'name="duration_seconds"\r\n\r\n%d\r\n' % seconds in body


def test_node_saves_the_video_and_returns_it(node, tmp_path):
    result = node()
    assert (tmp_path / "trueopen" / "vid_abc123.mp4").read_bytes() == clip()[2]
    assert result["ui"]["images"] == [{"filename": "vid_abc123.mp4", "subfolder": "trueopen", "type": "output"}]
    assert result["result"][0].get_stream_source() == str(tmp_path / "trueopen" / "vid_abc123.mp4")


@pytest.mark.parametrize("node", [nodes.TrueOpenImageToVideo, nodes.TrueOpenTextToImage])
def test_new_nodes_keep_the_seed_fixed(node):
    # ComfyUI's own default, randomize, would bill a new result on every run
    seed = node.INPUT_TYPES()["required"]["seed"]
    assert seed[1]["control_after_generate"] == "fixed"


def test_cancel_stops_the_workflow(node, gateway):
    gateway.on("GET", "/v1/videos/vid_abc123", lambda: model_management.interrupt_current_processing() or job("processing"))
    with pytest.raises(model_management.InterruptProcessingException):
        node()
    assert gateway.count("POST", "/v1/videos/vid_abc123/cancel") == 1
    assert not model_management.processing_interrupted()  # the next workflow must not be interrupted too


@pytest.fixture
def image_node(gateway, monkeypatch):
    monkeypatch.setenv("TRUEOPEN_API_KEY", KEY)
    monkeypatch.setattr(client_module.Client.__init__, "__defaults__", (gateway.url,))
    gateway.on("GET", "/v1/models?modality=image", image_models("illustrious/xl"))
    gateway.on("POST", "/v1/images/generations", image_answer())
    return lambda: nodes.TrueOpenTextToImage().generate("a cat", "blurry", "832x1024", 7)


def test_image_node_returns_a_comfyui_image(image_node, gateway):
    (image,) = image_node()
    assert (tuple(image.shape), image.dtype) == ((1, 48, 64, 3), torch.float32)
    assert image[0, 0, 0].tolist() == [1.0, 0.0, 0.0]
    assert json.loads(gateway.requests[1][3]) == {
        "model": "illustrious/xl", "prompt": "a cat", "negative_prompt": "blurry", "size": "832x1024", "seed": 7
    }


def test_cancelling_an_image_stops_the_workflow(image_node, gateway):
    gateway.on("POST", "/v1/images/generations", lambda: model_management.interrupt_current_processing() or time.sleep(1) or image_answer())
    with pytest.raises(model_management.InterruptProcessingException):
        image_node()
    assert not model_management.processing_interrupted()
