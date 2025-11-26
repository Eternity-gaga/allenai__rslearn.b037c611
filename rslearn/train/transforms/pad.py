"""Pad transform."""

from typing import Any

import torch
import torchvision

from .transform import Transform


class Pad(Transform):
    """Pad (or crop) inputs to a fixed size."""

    def __init__(
        self,
        size: int | tuple[int, int],
        mode: str = "topleft",
        image_selectors: list[str] = ["image"],
        box_selectors: list[str] = [],
    ):
        """Initialize a new Crop.

        Result will be (input - mean) / std.

        Args:
            size: the size to pad to, or a min/max range of pad sizes. If the image is
                larger than this size, then it is cropped instead.
            mode: "center" (default) to apply padding equally on all sides, or
                "topleft" to only apply it on the bottom and right.
            image_selectors: image items to transform.
            box_selectors: boxes items to transform.
        """
        super().__init__()
        if isinstance(size, int):
            self.size = (size, size + 1)
        else:
            self.size = size

        self.mode = mode
        self.image_selectors = image_selectors
        self.box_selectors = box_selectors

    def sample_state(self) -> dict[str, Any]:
        """Randomly decide how to transform the input.

        Returns:
            dict of sampled choices
        """
        return {"size": torch.randint(low=self.size[0], high=self.size[1], size=())}

    def apply_image(self, image: torch.Tensor, state: dict[str, bool]
        ) ->torch.Tensor:
        """Apply the sampled state on the specified image.

        Args:
            image: the image to transform.
            state: the sampled state.
        """
        target_size = state["size"].item()
        _, h, w = image.shape
    
        # Calculate padding or cropping needed
        pad_h = max(target_size - h, 0)
        pad_w = max(target_size - w, 0)
    
        if self.mode == "center":
            # For center mode, split padding between top/bottom and left/right
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
        else:  # topleft mode
            # For topleft mode, all padding goes to bottom and right
            pad_top, pad_left = 0, 0
            pad_bottom, pad_right = pad_h, pad_w
    
        # Apply padding if needed
        if pad_h > 0 or pad_w > 0:
            image = torchvision.transforms.functional.pad(
                image, 
                padding=[pad_left, pad_top, pad_right, pad_bottom]
            )
        else:
            # Apply cropping if image is larger than target size
            if self.mode == "center":
                crop_top = (h - target_size) // 2
                crop_left = (w - target_size) // 2
            else:  # topleft mode
                crop_top, crop_left = 0, 0
        
            image = torchvision.transforms.functional.crop(
                image, 
                top=crop_top, 
                left=crop_left, 
                height=target_size, 
                width=target_size
            )
    
        return image

    def apply_boxes(self, boxes: Any, state: dict[str, bool]) -> torch.Tensor:
        """Apply the sampled state on the specified image.

        Args:
            boxes: the boxes to transform.
            state: the sampled state.
        """
        raise NotImplementedError

    def forward(
        self, input_dict: dict[str, Any], target_dict: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Apply transform over the inputs and targets.

        Args:
            input_dict: the input
            target_dict: the target

        Returns:
            transformed (input_dicts, target_dicts) tuple
        """
        state = self.sample_state()
        self.apply_fn(
            self.apply_image, input_dict, target_dict, self.image_selectors, state=state
        )
        self.apply_fn(
            self.apply_boxes, input_dict, target_dict, self.box_selectors, state=state
        )
        return input_dict, target_dict
