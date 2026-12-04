"""Access measured spectra while keeping missing stitched pixels out of analysis."""

import numpy as np


class _MeasuredSpectra:
    """Index valid rows in batches without copying a whole stitched spectral cube."""

    def __init__(self, data, mask):
        self.data = data
        self.indices = np.flatnonzero(mask)
        self.shape = (len(self.indices), data.shape[-1])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        return self.data[self.indices[key]]

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.data[self.indices], dtype=dtype)


def measured_spectra(obj):
    data = np.asarray(obj.spectral_data).reshape(-1, obj.spectral_data.shape[-1])
    mask = getattr(obj, "_measured_mask", None)
    return data if mask is None else _MeasuredSpectra(data, mask)


def abundance_map(obj, predictions):
    mask = getattr(obj, "_measured_mask", None)
    spatial_shape = obj.spectral_data.shape[:-1]
    if mask is not None:
        restored = np.full((int(np.prod(spatial_shape)), predictions.shape[-1]), np.nan, dtype=np.float32)
        restored[mask] = predictions
        predictions = restored
    return np.moveaxis(predictions.reshape(spatial_shape + (predictions.shape[-1],)), -1, 0)
