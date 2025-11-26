"""FreezeUnfreeze callback."""

import torch
from lightning.pytorch import LightningModule
from lightning.pytorch.callbacks import BaseFinetuning
from torch.optim.optimizer import Optimizer


class FreezeUnfreeze(BaseFinetuning):
    """Freezes a module and optionally unfreezes it after a number of epochs."""

    def __init__(self, module_selector: list[str | int], unfreeze_at_epoch:
        (int | None)=None, unfreeze_lr_factor: float=1) ->None:
        """Creates a new FreezeUnfreeze.

        Args:
            module_selector: list of keys to access the target module to freeze. For
                example, the selector for backbone.encoder is ["backbone", "encoder"].
            unfreeze_at_epoch: optionally unfreeze the target module after this many
                epochs.
            unfreeze_lr_factor: if unfreezing, how much lower to set the learning rate
                of this module compared to the default learning rate after unfreezing,
                e.g. 10 to set it 10x lower. Default is 1 to use same learning rate.
        """
        super().__init__()
        self.module_selector = module_selector
        self.unfreeze_at_epoch = unfreeze_at_epoch
        self.unfreeze_lr_factor = unfreeze_lr_factor
        self._target_module = None

    def _get_target_module(self, pl_module: LightningModule) ->torch.nn.Module:
        """Get the target module to freeze/unfreeze using the selector."""
        module = pl_module
        for key in self.module_selector:
            if isinstance(key, int):
                # Handle integer keys (for sequential modules)
                module = module[key]
            else:
                # Handle string keys (for named modules)
                module = getattr(module, key)
        return module

    def freeze_before_training(self, pl_module: LightningModule) ->None:
        """Freeze the model at the beginning of training."""
        self._target_module = self._get_target_module(pl_module)
        self.freeze(self._target_module)

    def finetune_function(self, pl_module: LightningModule, current_epoch:
        int, optimizer: Optimizer) ->None:
        """Check whether we should unfreeze the model on each epoch."""
        if (self.unfreeze_at_epoch is not None and 
            current_epoch == self.unfreeze_at_epoch and
            self._target_module is not None):
            
            # Unfreeze the module
            self.unfreeze_and_add_param_group(
                modules=self._target_module,
                optimizer=optimizer,
                lr=self._current_lr / self.unfreeze_lr_factor,
                initial_denom_lr=self.unfreeze_lr_factor
            )
