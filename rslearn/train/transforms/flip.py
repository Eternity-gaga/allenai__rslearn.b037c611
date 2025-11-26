"""Flip transform."""

from typing import Any

import torch

from .transform import Transform


class Flip(Transform):
    """Flip inputs horizontally and/or vertically."""

    def __init__(
        self,
        horizontal: bool = True,
        vertical: bool = True,
        image_selectors: list[str] = ["image"],
        box_selectors: list[str] = [],
    ):
        """Initialize a new Flip.

        Args:
            horizontal: whether to randomly flip horizontally
            vertical: whether to randomly flip vertically
            image_selectors: image items to transform.
            box_selectors: boxes items to transform.
        """
        super().__init__()
        self.horizontal = horizontal
        self.vertical = vertical
        self.image_selectors = image_selectors
        self.box_selectors = box_selectors

    def sample_state(self) -> dict[str, bool]:
        """Randomly decide how to transform the input.

        Returns:
            dict of sampled choices
        """
        horizontal = False
        if self.horizontal:
            horizontal = torch.randint(low=0, high=2, size=()) == 0
        vertical = False
        if self.vertical:
            vertical = torch.randint(low=0, high=2, size=()) == 0
        return {
            "horizontal": horizontal,
            "vertical": vertical,
        }

    def apply_image(self, image: torch.Tensor, state: dict[str, bool]) -> torch.Tensor:
        """Apply the sampled state on the specified image.

        Args:
            image: the image to transform.
            state: the sampled state.
        """
        if state["horizontal"]:
            image = torch.flip(image, dims=[-1])
        if state["vertical"]:
            image = torch.flip(image, dims=[-2])
        return image

    def apply_boxes(self, boxes: dict[str, torch.Tensor], state: dict[str, bool]
        ) ->dict[str, torch.Tensor]:
        """Apply the sampled state on the specified image.

        Args:
            boxes: the boxes to transform.
            state: the sampled state.
        """
        transformed_boxes = {}
        for key, box_tensor in boxes.items():
            # Make a copy to avoid modifying the original
            boxes_flipped = box_tensor.clone()
        
            if state["horizontal"]:
                # Flip x coordinates (assuming coordinates are normalized [0,1])
                boxes_flipped[:, [0, 2]] = 1.0 - boxes_flipped[:, [2, 0]]
        
            if state["vertical"]:
                # Flip y coordinates (assuming coordinates are normalized [0,1])
                boxes_flipped[:, [1, 3]] = 1.0 - boxes_flipped[:, [3, 1]]
            
            transformed_boxes[key] = boxes_flipped
    
        return transformed_boxes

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
