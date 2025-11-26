"""MultiTaskModel for rslearn."""

from typing import Any

import torch


class MultiTaskModel(torch.nn.Module):
    """MultiTask model wrapper.

    MultiTaskModel first passes its inputs through the sequential encoder models.

    Then, it applies one sequential decoder for each configured task. It computes
    outputs and loss using the final module in the decoder.
    """

    def __init__(
        self, encoder: list[torch.nn.Module], decoders: dict[str, list[torch.nn.Module]]
    ):
        """Initialize a new MultiTaskModel.

        Args:
            encoder: modules to compute intermediate feature representations.
            decoders: modules to compute outputs and loss, should match number of tasks.
        """
        super().__init__()
        self.encoder = torch.nn.Sequential(*encoder)
        self.decoders = torch.nn.ModuleDict(
            {name: torch.nn.ModuleList(decoder) for name, decoder in decoders.items()}
        )

    def forward(self, inputs: list[dict[str, Any]], targets: (list[dict[str,
        Any]] | None)=None) ->tuple[list[dict[str, Any]], dict[str, torch.Tensor]]:
        """Apply the sequence of modules on the inputs.

        Args:
            inputs: list of input dicts
            targets: optional list of target dicts

        Returns:
            tuple (outputs, loss_dict) from the last module.
        """
        # Pass inputs through encoder
        encoded = self.encoder(inputs)
    
        outputs = []
        loss_dict = {}
    
        # Process each task's decoder
        for task_name, decoder in self.decoders.items():
            # Pass through decoder modules
            task_output = encoded
            for module in decoder[:-1]:
                task_output = module(task_output)
        
            # Get outputs from last module
            last_module = decoder[-1]
            if targets is not None:
                task_output, task_loss = last_module(task_output, targets)
                loss_dict[task_name] = task_loss
            else:
                task_output = last_module(task_output)
        
            outputs.append(task_output)
    
        return outputs, loss_dict
