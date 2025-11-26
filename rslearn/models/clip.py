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
        """TODO: Implement this function"""
        super().__init__()
        self.encoder = AutoModelForZeroShotImageClassification.from_pretrained(model_name)
        self.processor = AutoProcessor.from_pretrained(model_name)
    
        # Set output dimensions based on model name
        if "patch14" in model_name:
            patch_size = 14
        elif "patch16" in model_name:
            patch_size = 16
        else:
            raise ValueError(f"Unknown patch size for model {model_name}")
    
        if "336" in model_name:
            image_size = 336
        elif "224" in model_name:
            image_size = 224
        else:
            raise ValueError(f"Unknown image size for model {model_name}")
    
        self.height = self.width = image_size // patch_size
        self.num_features = self.encoder.config.hidden_size

    def forward(self, inputs: list[dict[str, Any]]) -> list[torch.Tensor]:
        """Compute outputs from the backbone.

        Inputs:
            inputs: input dicts that must include "image" key containing the image to
                process. The images should have values 0-255.

        Returns:
            list of feature maps. The ViT produces features at one scale, so the list
                contains a single Bx24x24x1024 feature map.
        """
        device = inputs[0]["image"].device
        clip_inputs = self.processor(
            images=[inp["image"].cpu().numpy().transpose(1, 2, 0) for inp in inputs],
            return_tensors="pt",
            padding=True,
        )
        pixel_values = clip_inputs["pixel_values"].to(device)
        output = self.encoder(pixel_values=pixel_values)
        # Ignore class token output which is before the patch tokens.
        image_features = output.last_hidden_state[:, 1:, :]
        batch_size = image_features.shape[0]

        # 576x1024 -> HxWxC
        return [
            image_features.reshape(
                batch_size, self.height, self.width, self.num_features
            ).permute(0, 3, 1, 2)
        ]
