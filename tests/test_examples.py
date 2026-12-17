import json

from conftest import ROOT
from PIL import Image

EXAMPLES = ROOT / "example_workflows"


def test_video_example_uses_the_picture_next_to_it():
    workflow = json.loads((EXAMPLES / "image_to_video.json").read_text())
    name = next(n for n in workflow["nodes"] if n["type"] == "LoadImage")["widgets_values"][0]
    assert name == "image_to_video.jpg"  # ComfyUI also shows it as the thumbnail of the template
    with Image.open(EXAMPLES / name) as picture:
        picture.load()
        assert picture.format == "JPEG" and picture.size == (1024, 768)
        # ComfyUI puts the prompt and the workflow into the pictures it saves.
        assert set(picture.info) <= {"jfif", "jfif_version", "jfif_unit", "jfif_density"}
