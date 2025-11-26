"""rslearn PredictionWriter implementation."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import BasePredictionWriter
from upath import UPath

from rslearn.config import (
    LayerType,
    RasterFormatConfig,
    RasterLayerConfig,
    VectorLayerConfig,
)
from rslearn.dataset import Dataset, Window, get_window_layer_dir
from rslearn.utils.array import copy_spatial_array
from rslearn.utils.raster_format import load_raster_format
from rslearn.utils.vector_format import load_vector_format

from .lightning_module import RslearnLightningModule


class PatchPredictionMerger:
    """Base class for merging predictions from multiple patches."""

    def merge(self, outputs: Sequence[Any]) -> tuple[Sequence[Any]]:
        """Merge the outputs.

        Args:
            outputs: the outputs to process.

        Returns:
            the merged outputs.
        """
        raise NotImplementedError


class RslearnWriter(BasePredictionWriter):
    """A writer that writes predictions back into the rslearn dataset.

    The predictions are stored in a specified output layer, which must not exist yet
    for each window being processed.
    """

    def __init__(
        self,
        path: str,
        output_layer: str,
        path_options: dict[str, Any] = {},
        selector: list[str] = [],
        merger: PatchPredictionMerger | None = None,
    ):
        """Create a new RslearnWriter.

        Args:
            path: the dataset root directory.
            output_layer: which layer to write the outputs under.
            path_options: additional options for path to pass to fsspec
            selector: keys to access the desired output in the output dict if needed.
                e.g ["key1", "key2"] gets output["key1"]["key2"]
            merger: merger to use to merge outputs from overlapped patches.
        """
        super().__init__(write_interval="batch")
        self.output_layer = output_layer
        self.selector = selector
        self.path = UPath(path, **path_options)
        self.dataset = Dataset(self.path)
        self.layer_config = self.dataset.layers[self.output_layer]
        # TODO: This is a bit of a hack to get the type checker to be happy.
        self.format: Any
        if self.layer_config.layer_type == LayerType.RASTER:
            assert isinstance(self.layer_config, RasterLayerConfig)
            band_cfg = self.layer_config.band_sets[0]
            self.format = load_raster_format(
                RasterFormatConfig(band_cfg.format["name"], band_cfg.format)
            )
        elif self.layer_config.layer_type == LayerType.VECTOR:
            assert isinstance(self.layer_config, VectorLayerConfig)
            self.format = load_vector_format(self.layer_config.format)
        else:
            raise ValueError(f"invalid layer type {self.layer_config.layer_type}")

        self.merger = merger

        # Map from window name to pending data to write.
        # This is used when windows are split up into patches, so the data from all the
        # patches of each window need to be reconstituted.
        self.pending_outputs: dict[str, Any] = {}

    def write_on_batch_end(self, trainer: Trainer, pl_module: LightningModule,
        prediction: Sequence[Any], batch_indices: Sequence[Any], batch: Any,
        batch_idx: int, dataloader_idx: int) ->None:
        """Write a batch of predictions into the rslearn dataset.

        Args:
            trainer: the trainer.
            pl_module: the LightningModule.
            prediction: the prediction to write.
            batch_indices: batch indices.
            batch: the batch that was input to the model.
            batch_idx: the batch index.
            dataloader_idx: the index in the dataloader.
        """
        if not isinstance(pl_module, RslearnLightningModule):
            return

        # Get the actual predictions by following the selector path if needed
        output = prediction
        for key in self.selector:
            output = output[key]

        # Get the window information from the batch
        windows = batch["window"]
        if not isinstance(windows, list):
            windows = [windows]

        # Process each prediction in the batch
        for i, window in enumerate(windows):
            window_name = window.name
            window_output = output[i] if len(output) > 1 else output[0]

            # If we have a merger, accumulate predictions for the window
            if self.merger is not None:
                if window_name not in self.pending_outputs:
                    self.pending_outputs[window_name] = []
                self.pending_outputs[window_name].append(window_output)
                continue

            # For raster data, write with spatial alignment
            if self.layer_config.layer_type == LayerType.RASTER:
                window_dir = get_window_layer_dir(self.path, window_name, self.output_layer)
                window_dir.mkdir(parents=True, exist_ok=True)
                self.format.write(
                    window_dir,
                    window_output,
                    window=window,
                    transform=window.transform,
                    crs=window.crs,
                )
            # For vector data, write directly
            elif self.layer_config.layer_type == LayerType.VECTOR:
                window_dir = get_window_layer_dir(self.path, window_name, self.output_layer)
                window_dir.mkdir(parents=True, exist_ok=True)
                self.format.write(window_dir, window_output)
