"""Swin Transformer."""

from typing import Any

import torch
import torchvision
from torchvision.models.swin_transformer import (
    Swin_B_Weights,
    Swin_S_Weights,
    Swin_T_Weights,
    Swin_V2_B_Weights,
    Swin_V2_S_Weights,
    Swin_V2_T_Weights,
)


class Swin(torch.nn.Module):
    """A Swin Transformer model.

    It can either be used stand-alone for classification, or as a feature extractor in
    combination with other decoder modules.
    """

    def __init__(self, arch: str='swin_v2_b', pretrained: bool=False,
        input_channels: int=3, output_layers: (list[int] | None)=None,
        num_outputs: int=1000) ->None:
        """Instantiate a new Swin instance.

        Args:
            arch: the architecture, e.g. "swin_v2_b" (default) or "swin_t"
            pretrained: set True to use ImageNet pre-trained weights
            input_channels: number of input channels (default 3)
            output_layers: list of layers to output, default use as classification
                model. For feature extraction, [1, 3, 5, 7] is recommended.
            num_outputs: number of output logits, defaults to 1000 which matches the
                pretrained models.
        """
        super().__init__()
        self.output_layers = output_layers
        self.num_outputs = num_outputs
        
        # Map architecture to torchvision model and weights
        model_map = {
            'swin_t': (torchvision.models.swin_t, Swin_T_Weights),
            'swin_s': (torchvision.models.swin_s, Swin_S_Weights),
            'swin_b': (torchvision.models.swin_b, Swin_B_Weights),
            'swin_v2_t': (torchvision.models.swin_v2_t, Swin_V2_T_Weights),
            'swin_v2_s': (torchvision.models.swin_v2_s, Swin_V2_S_Weights),
            'swin_v2_b': (torchvision.models.swin_v2_b, Swin_V2_B_Weights),
        }
        
        if arch not in model_map:
            raise ValueError(f"Unknown architecture: {arch}")
            
        model_fn, weights_class = model_map[arch]
        weights = weights_class.DEFAULT if pretrained else None
        
        # Initialize model
        self.model = model_fn(weights=weights)
        
        # Modify input channels if needed
        if input_channels != 3:
            old_conv = self.model.features[0][0]
            self.model.features[0][0] = torch.nn.Conv2d(
                input_channels, old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None
            )
            
        # Modify output layer if needed
        if num_outputs != 1000:
            old_head = self.model.head
            self.model.head = torch.nn.Linear(
                old_head.in_features, num_outputs
            )

    def get_backbone_channels(self) -> list[tuple[int, int]]:
        """Returns the output channels of this model when used as a backbone.

        The output channels is a list of (downsample_factor, depth) that corresponds
        to the feature maps that the backbone returns. For example, an element [2, 32]
        indicates that the corresponding feature map is 1/2 the input resolution and
        has 32 channels.

        Returns:
            the output channels of the backbone as a list of (downsample_factor, depth)
            tuples.
        """
        # Standard Swin Transformer feature map channels and downsampling factors
        return [
            (4, 96),    # Stage 1 output
            (8, 192),   # Stage 2 output
            (16, 384),  # Stage 3 output
            (32, 768)   # Stage 4 output
        ]

    def forward(self, inputs: list[dict[str, Any]]) -> list[torch.Tensor]:
        """Compute outputs from the backbone.

        If output_layers is set, then the outputs are multi-scale feature maps;
        otherwise, the model is being used for classification so the outputs are class
        probabilities and the loss.

        Inputs:
            inputs: input dicts that must include "image" key containing the image to
                process.
        """
        images = [x['image'] for x in inputs]
        batch = torch.stack(images)
        
        if self.output_layers is not None:
            # Feature extraction mode
            outputs = []
            x = self.model.features[0](batch)
            
            for i, block in enumerate(self.model.features[1:]):
                x = block(x)
                if i + 1 in self.output_layers:  # +1 because we already processed features[0]
                    outputs.append(x)
            
            return outputs
        else:
            # Classification mode
            return [self.model(batch)]
