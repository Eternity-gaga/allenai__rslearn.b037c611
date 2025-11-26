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
        self.arch = arch
        self.output_layers = output_layers
        self.num_outputs = num_outputs
    
        # Determine which model and weights to use
        weights = None
        if pretrained:
            if arch == 'swin_t':
                weights = Swin_T_Weights.IMAGENET1K_V1
            elif arch == 'swin_s':
                weights = Swin_S_Weights.IMAGENET1K_V1
            elif arch == 'swin_b':
                weights = Swin_B_Weights.IMAGENET1K_V1
            elif arch == 'swin_v2_t':
                weights = Swin_V2_T_Weights.IMAGENET1K_V1
            elif arch == 'swin_v2_s':
                weights = Swin_V2_S_Weights.IMAGENET1K_V1
            elif arch == 'swin_v2_b':
                weights = Swin_V2_B_Weights.IMAGENET1K_V1
    
        # Initialize the model
        if arch in ['swin_t', 'swin_s', 'swin_b']:
            self.model = torchvision.models.swin_transformer.swin_t(weights=weights)
        elif arch in ['swin_v2_t', 'swin_v2_s', 'swin_v2_b']:
            self.model = torchvision.models.swin_transformer.swin_v2_t(weights=weights)
        else:
            raise ValueError(f"Unknown architecture: {arch}")
    
        # Adjust input channels if needed
        if input_channels != 3:
            # Get the first layer (patch embedding)
            first_layer = self.model.features[0][0]
            # Create new conv layer with correct input channels
            new_layer = torch.nn.Conv2d(
                input_channels,
                first_layer.out_channels,
                kernel_size=first_layer.kernel_size,
                stride=first_layer.stride,
                padding=first_layer.padding,
            )
            # Copy weights if pretrained (repeating channel weights)
            if pretrained:
                with torch.no_grad():
                    new_layer.weight.data = first_layer.weight.data.repeat(1, input_channels // 3, 1, 1)
                    if first_layer.bias is not None:
                        new_layer.bias.data = first_layer.bias.data
            # Replace the layer
            self.model.features[0][0] = new_layer
    
        # Adjust output layer if needed
        if num_outputs != 1000:
            in_features = self.model.head.in_features
            self.model.head = torch.nn.Linear(in_features, num_outputs)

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
        assert self.output_layers

        if self.arch in ["swin_b", "swin_v2_b"]:
            all_out_channels = [
                (4, 128),
                (4, 128),
                (4, 128),
                (8, 256),
                (8, 256),
                (16, 512),
                (16, 512),
                (32, 1024),
                (32, 1024),
            ]
        elif self.arch in ["swin_s", "swin_v2_s", "swin_t", "swin_v2_t"]:
            all_out_channels = [
                (4, 96),
                (4, 96),
                (8, 192),
                (8, 192),
                (16, 384),
                (16, 384),
                (32, 768),
                (32, 768),
            ]
        return [all_out_channels[idx] for idx in self.output_layers]

    def forward(
        self,
        inputs: list[dict[str, Any]],
    ) -> list[torch.Tensor]:
        """Compute outputs from the backbone.

        If output_layers is set, then the outputs are multi-scale feature maps;
        otherwise, the model is being used for classification so the outputs are class
        probabilities and the loss.

        Inputs:
            inputs: input dicts that must include "image" key containing the image to
                process.
        """
        images = torch.stack([inp["image"] for inp in inputs], dim=0)

        if self.output_layers:
            layer_features = []
            x = images
            for layer in self.model.features:
                x = layer(x)
                layer_features.append(x.permute(0, 3, 1, 2))
            return [layer_features[idx] for idx in self.output_layers]

        else:
            return self.model(images)
