from server import PromptServer

from .trueopen.nodes import TrueOpenImageToVideo, TrueOpenTextToImage, drop_unknown_inputs

NODE_CLASS_MAPPINGS = {"TrueOpenImageToVideo": TrueOpenImageToVideo, "TrueOpenTextToImage": TrueOpenTextToImage}
NODE_DISPLAY_NAME_MAPPINGS = {"TrueOpenImageToVideo": "TrueOpen Image to Video", "TrueOpenTextToImage": "TrueOpen Text to Image"}

PromptServer.instance.add_on_prompt_handler(drop_unknown_inputs)
