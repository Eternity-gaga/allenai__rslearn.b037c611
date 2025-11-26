"""MultiTaskModel for rslearn."""

from typing import Any

import torch


class MultiTaskModel(torch.nn.Module):
    """MultiTask model wrapper.

    MultiTaskModel first passes its inputs through the sequential encoder models.

    Then, it applies one sequential decoder for each configured task. It computes
    outputs and loss using the final module in the decoder.
    """

    def __init__(self, encoder: list[torch.nn.Module], decoders: dict[str,
        list[torch.nn.Module]]):
        """Initialize a new MultiTaskModel.

        Args:
            encoder: modules to compute intermediate feature representations.
            decoders: modules to compute outputs and loss, should match number of tasks.
        """
        super().__init__()
        self.encoder = torch.nn.Sequential(*encoder)
        self.decoders = torch.nn.ModuleDict()
        for task_name, decoder_modules in decoders.items():
            self.decoders[task_name] = torch.nn.Sequential(*decoder_modules)

    def forward(self, inputs: list[dict[str, Any]], targets: (list[dict[str,
        Any]] | None)=None) -> tuple[list[dict[str, Any]], dict[str, torch.
        Tensor]]:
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
        
        # Process through each task's decoder
        for task_name, decoder in self.decoders.items():
            # Get targets for this task if available
            task_targets = None
            if targets is not None:
                task_targets = [t.get(task_name) for t in targets]
            
            # Forward pass through decoder
            task_output = decoder((encoded, task_targets))
            
            # Handle output based on decoder's return type
            if isinstance(task_output, tuple):
                # If decoder returns (output, loss)
                output, loss = task_output
                loss_dict[task_name] = loss
            else:
                # If decoder only returns output
                output = task_output
                
            outputs.append({task_name: output})
        
        return outputs, loss_dict
