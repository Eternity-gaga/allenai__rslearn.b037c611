"""A single convolutional layer."""

import torch


class Conv(torch.nn.Module):
    """A single convolutional layer.

    It inputs a set of feature maps; the conv layer is applied to each feature map
    independently, and list of outputs is returned.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size:
        int, padding: str='same', stride: int=1, activation: torch.nn.
        Module=torch.nn.ReLU(inplace=True)):
        """Initialize a Conv.

        Args:
            in_channels: number of input channels.
            out_channels: number of output channels.
            kernel_size: kernel size
            padding: either "same" or "valid" to control padding
            stride: stride to apply.
            activation: activation to apply after convolution
        """
        super().__init__()
        
        # Calculate padding for 'same' padding
        if padding == 'same':
            padding_size = kernel_size // 2
        elif padding == 'valid':
            padding_size = 0
        else:
            raise ValueError("padding must be 'same' or 'valid'")
            
        self.conv = torch.nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding_size
        )
        self.activation = activation

    def forward(self, features: list[torch.Tensor], inputs: list[torch.Tensor]
        ) ->list[torch.Tensor]:
        """Compute flat output vector from multi-scale feature map.

        Args:
            features: list of feature maps at different resolutions.
            inputs: original inputs (ignored).

        Returns:
            flat feature vector
        """
        outputs = []
        for feature in features:
            x = self.conv(feature)
            if self.activation is not None:
                x = self.activation(x)
            outputs.append(x)
        return outputs
