"""OpenAI CLIP models."""

from typing import Any

import torch
from transformers import AutoModelForZeroShotImageClassification, AutoProcessor


class CLIP(torch.nn.Module):
    """CLIP image encoder."""

    def __init__(self, model_name: str):
        """Instantiate a new CLIP instance.

        Args:
            model_name: the model name like "openai/clip-vit-large-patch14-336".
        """
        super().__init__()
        self.model = AutoModelForZeroShotImageClassification.from_pretrained(model_name)
        self.processor = AutoProcessor.from_pretrained(model_name)

    def forward(self, inputs: list[dict[str, Any]]) -> list[torch.Tensor]:
        """Compute outputs from the backbone.

        Inputs:
            inputs: input dicts that must include "image" key containing the image to
                process. The images should have values 0-255.

        Returns:
            list of feature maps. The ViT produces features at one scale, so the list
                contains a single Bx24x24x1024 feature map.
        """
        images = [x["image"] for x in inputs]
        processed = self.processor(images=images, return_tensors="pt")
        outputs = self.model.vision_model(**processed)
        return [outputs.last_hidden_state]
