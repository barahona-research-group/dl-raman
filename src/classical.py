"""VCA endmember extraction followed by nonnegative least-squares unmixing."""

import time

import numpy as np
from scipy.linalg import qr
from scipy.optimize import nnls

from .vca import _vca
from .spectral_data import measured_spectra, abundance_map


def vca_nnls(raman_objects, *, num_endmembers, max_vca_spectra=100_000,
             seed=42, batch_size=256, progress=None, result_callback=None):
    arrays = [measured_spectra(obj) for obj in raman_objects]
    offsets = np.cumsum([0] + [len(array) for array in arrays])
    count = min(max_vca_spectra or int(offsets[-1]), int(offsets[-1]))
    if num_endmembers > min(count, arrays[0].shape[-1]):
        raise ValueError("VCA needs at least as many sampled spectra and spectral channels as endmembers.")

    def report(message, current=None, total=None, *, log=True):
        if log:
            print(message, flush=True)
        if progress:
            progress(message, current, total)

    report(f"Extracting {num_endmembers} endmembers with VCA using {count:,} spectra...")
    indices = (np.arange(count) if count == offsets[-1] else
               np.sort(np.random.default_rng(seed).choice(offsets[-1], count, replace=False)))
    sample = np.empty((count, arrays[0].shape[-1]), dtype=np.float32)
    for index, array in enumerate(arrays):
        mask = (indices >= offsets[index]) & (indices < offsets[index + 1])
        sample[mask] = array[indices[mask] - offsets[index]]
    endmembers = np.asarray(_vca(sample, num_endmembers, seed=seed), dtype=np.float64)
    del sample, indices
    if not np.isfinite(endmembers).all():
        raise ValueError("VCA could not extract finite endmembers. Try fewer endmembers or more varied spectra.")

    # This shared QR projection preserves the NNLS objective while reducing each
    # solve from the number of spectral channels to the number of endmembers.
    basis, coefficients = qr(endmembers.T, mode="economic")
    abundance_maps = []
    for index, (obj, array) in enumerate(zip(raman_objects, arrays)):
        report(f"Fitting abundances (NNLS): file {index + 1}/{len(arrays)}.", 0, len(array))
        abundances = np.empty((len(array), num_endmembers), dtype=np.float32)
        last_update = time.monotonic()
        for start in range(0, len(array), batch_size):
            stop = min(start + batch_size, len(array))
            projected = array[start:stop] @ basis
            for row, spectrum in enumerate(projected, start=start):
                try:
                    abundances[row] = nnls(coefficients, spectrum, maxiter=max(30, 10 * num_endmembers))[0]
                except RuntimeError as exc:
                    raise ValueError(f"NNLS did not converge for file {index + 1}, spectrum {row + 1}. Try fewer endmembers.") from exc
            if time.monotonic() - last_update >= 1 or stop == len(array):
                report(f"Fitting abundances (NNLS): file {index + 1}/{len(arrays)}, {stop:,}/{len(array):,} spectra.", stop, len(array), log=False)
                last_update = time.monotonic()
        spatial_abundances = abundance_map(obj, abundances)
        if result_callback:
            result_callback(index, spatial_abundances, endmembers)
        else:
            abundance_maps.append(spatial_abundances)
    return abundance_maps, endmembers
