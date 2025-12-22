import cv2
import base64
import numpy as np

from PIL import Image
from io import BytesIO
import torch


class LoadImageFromBase64:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "data": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    FUNCTION = "main"
    CATEGORY = "image"

    def convert_color(self, image: np.ndarray) -> np.ndarray:
        code = cv2.COLOR_BGRA2RGB if image.ndim > 2 and image.shape[2] >= 4 else cv2.COLOR_BGR2RGB
        return cv2.cvtColor(image, code)

    def main(self, data: str) -> tuple[torch.Tensor, torch.Tensor]:
        nparr = np.frombuffer(base64.b64decode(data), np.uint8)

        result = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
        channels = cv2.split(result)
        if len(channels) > 3:
            mask = channels[3].astype(np.float32) / 255.0
            mask = torch.from_numpy(mask)
        else:
            mask = torch.ones(channels[0].shape, dtype=torch.float32, device="cpu")

        result = self.convert_color(result)
        result = result.astype(np.float32) / 255.0
        image = torch.from_numpy(result)[None,]
        return image, mask.unsqueeze(0)


class ConvertImageToBase64:
    def __init__(self):
        self.type = "output"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "main"
    OUTPUT_NODE = True
    CATEGORY = "image"

    def main(self, images: torch.Tensor) -> list[dict[str, str]]:
        results: list[dict[str, str]] = list()

        for image in images:
            buffer = BytesIO()
            image_array = 255.0 * image.cpu().numpy()
            Image.fromarray(np.clip(image_array, 0, 255).astype(np.uint8)).save(buffer, format="PNG")
            result = base64.b64encode(buffer.getbuffer()).decode("utf-8")

            results.append({"base64": result})

        return { "ui": { "images": results } }


NODE_CLASS_MAPPINGS = {
    'LoadImageFromBase64': LoadImageFromBase64,
    'ConvertImageToBase64': ConvertImageToBase64,
}


NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImageFromBase64": "Load Image From Base64",
    "ConvertImageToBase64": "Convert Image To Base64",
}
