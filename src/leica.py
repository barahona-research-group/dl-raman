"""Load Leica CRS wavelength scans from LIF and metadata-preserving OME-TIFF.

Based on the supplied SRS parser and CARS notebooks. The excitation wavelength
coordinate (Λ) is converted to Raman shift using the fixed CRS laser line.
"""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


PRIVATE_METADATA_TAG = 65000


def _walk_dicts(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_dicts(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk_dicts(child)


def _wavelength_nm(values, unit):
    factors = {"m": 1e9, "nm": 1, "µm": 1e3, "um": 1e3}
    if unit not in factors:
        raise ValueError(f"Unsupported Leica wavelength unit: {unit!r}.")
    wavelengths = np.asarray(values, dtype=float) * factors[unit]
    if (wavelengths.ndim != 1 or wavelengths.size < 2
            or not np.isfinite(wavelengths).all() or np.any(wavelengths <= 0)):
        raise ValueError("The Leica scan needs at least two valid excitation wavelengths.")
    return wavelengths


def _raman_shift(wavelength_nm, metadata):
    entries = [entry for entry in _walk_dicts(metadata) if entry.get("PumpWavelength") is not None]
    crs_entries = [entry for entry in entries if entry.get("LaserName") == "CRS"]
    fixed_lines = np.asarray([float(entry["PumpWavelength"]) for entry in (crs_entries or entries)])
    if (not fixed_lines.size or not np.isfinite(fixed_lines).all()
            or np.any(fixed_lines <= 0) or not np.allclose(fixed_lines, fixed_lines[0])):
        raise ValueError("Could not identify one fixed CRS laser wavelength in the Leica metadata.")
    # Leica calls the fixed line PumpWavelength; both supplied loaders use this
    # scanned-minus-fixed reciprocal wavelength convention (nm -> cm^-1).
    shifts = 1e7 / wavelength_nm - 1e7 / fixed_lines[0]
    if np.unique(shifts).size != shifts.size:
        raise ValueError("The Leica wavelength scan contains repeated spectral coordinates.")
    return shifts


def _layout(shape, axes, band_axis, bands):
    axes = tuple(axes)
    if len(axes) != len(shape) or len(set(axes)) != len(axes) or not {"X", "Y"}.issubset(axes):
        raise ValueError(f"Expected Leica image axes containing X and Y; found {axes}.")
    if band_axis not in axes or band_axis in {"X", "Y", "Z"} or shape[axes.index(band_axis)] != bands:
        raise ValueError(f"Leica wavelength coordinates do not match image shape {shape} ({axes}).")
    spatial = ["X", "Y"]
    if "Z" in axes and shape[axes.index("Z")] > 1:
        spatial.append("Z")
    keep = spatial + [band_axis]
    extra = [i for i, axis in enumerate(axes) if axis not in keep]
    if any(shape[i] != 1 for i in extra):
        raise ValueError("Leica scans with multiple detector channels or time points must be exported separately.")
    remaining = [axis for axis in axes if axis in keep]
    order = tuple(remaining.index(axis) for axis in keep)
    return tuple(extra), order, [int(shape[axes.index(axis)]) for axis in spatial]


def _as_raman_object(data, axes, band_axis, shifts):
    import ramanspy as rp

    singleton_axes, order, spatial_shape = _layout(data.shape, axes, band_axis, len(shifts))
    data = np.transpose(np.squeeze(data, axis=singleton_axes), order)
    cls = rp.SpectralVolume if len(spatial_shape) == 3 else rp.SpectralImage
    return cls(data, shifts)


def _scan_info(index, name, shape, axes, band_axis, shifts):
    _, _, spatial_shape = _layout(shape, axes, band_axis, len(shifts))
    return {"id": str(index + 1), "name": name, "shape": spatial_shape,
            "bands": len(shifts), "range": [float(np.min(shifts)), float(np.max(shifts))]}


def _choose_scan(scans, selection):
    if not scans:
        raise ValueError("No Leica CRS wavelength scans were found. Ordinary images are not spectral scans.")
    if selection is None or selection == "":
        if len(scans) == 1:
            return scans[0]
        choices = ", ".join(f"{scan['id']}: {scan['name']}" for scan in scans)
        raise ValueError(f"Choose a Leica scan in the GUI, or use --leica-series NAME_OR_INDEX ({choices}).")
    matches = [scan for scan in scans if str(selection) in {scan["id"], scan["name"]}]
    if len(matches) != 1:
        raise ValueError(f"Leica scan {selection!r} was not found or is ambiguous. Choose its series index.")
    return matches[0]


def _open_lif(path):
    try:
        from liffile import LifFile
    except ImportError as exc:
        raise RuntimeError("LIF loading requires liffile. Run: python -m pip install -r requirements.txt") from exc
    return LifFile(path, squeeze=False)


def _lif_axis(image):
    dimensions = image.xml_element.findall(".//DimensionDescription")
    unit = next((dim.get("Unit") for dim in dimensions if dim.get("DimID") == "9"), None)
    wavelengths = _wavelength_nm(image.coords.get("Λ"), unit)
    return _raman_shift(wavelengths, image.attrs)


def _lif_scans(lif):
    return [_scan_info(index, image.name, image.shape, image.dims, "Λ", _lif_axis(image))
            for index, image in enumerate(lif.images) if image.sizes.get("Λ", 0) > 1]


def _ome_raman_metadata(tif):
    """Read explicit Raman coordinates from an OME Image Description, if present."""
    if not tif.ome_metadata:
        return {}
    images = ET.fromstring(tif.ome_metadata).findall("{*}Image")
    metadata = {}
    for index, image in enumerate(images):
        description = image.find("{*}Description")
        if description is None or not description.text:
            continue
        try:
            value = json.loads(description.text)
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict) and "wavenumbers_cm1" in value:
            metadata[index] = value
    return metadata


def _tiff_axis(series, ome_metadata=None):
    tag = series.pages[0].tags.get(PRIVATE_METADATA_TAG)
    if tag is None:
        if ome_metadata is not None:
            shifts = np.asarray(ome_metadata["wavenumbers_cm1"], dtype=float)
            if (shifts.ndim != 1 or len(shifts) < 2 or not np.isfinite(shifts).all()
                    or np.unique(shifts).size != shifts.size):
                raise ValueError("The OME-TIFF wavenumbers_cm1 metadata must contain distinct, finite Raman shifts.")
            if "C" not in series.axes or series.shape[series.axes.index("C")] != len(shifts):
                raise ValueError("The OME-TIFF Raman shift coordinates do not match its channel dimension.")
            return shifts, "C", series.name
        raise ValueError("OME-TIFF needs Raman calibration metadata: Leica wavelength/laser metadata "
                         "(TIFF tag 65000), or wavenumbers_cm1 in the OME Image Description. "
                         "Use the original LIF file or an export preserving this calibration.")
    metadata = json.loads(tag.value)
    coordinate = metadata.get("coordinates", {}).get("Λ")
    if coordinate is None:
        raise ValueError("No excitation wavelength coordinate (Λ) was found in the Leica OME-TIFF.")
    wavelengths = _wavelength_nm(coordinate.get("values"), coordinate.get("unit"))
    shifts = _raman_shift(wavelengths, metadata)
    # These exports map Λ to OME T; T is not a time axis in this case.
    mapping = metadata.get("series", {}).get("axis_mapping", {}).get("Λ")
    if mapping:
        band_axis = mapping.split()[0]
    else:
        candidates = [axis for axis, size in zip(series.axes, series.shape)
                      if axis not in {"X", "Y", "Z", "C", "S"} and size == len(shifts)]
        if len(candidates) != 1:
            raise ValueError("Could not identify the Leica wavelength dimension in the OME-TIFF metadata.")
        band_axis = candidates[0]
    return shifts, band_axis, metadata.get("series", {}).get("name", series.name)


def _tiff_scans(tif):
    scans = []
    ome_metadata = _ome_raman_metadata(tif)
    for index, series in enumerate(tif.series):
        if series.pages[0].tags.get(PRIVATE_METADATA_TAG) is not None or index in ome_metadata:
            shifts, band_axis, name = _tiff_axis(series, ome_metadata.get(index))
            scans.append(_scan_info(index, name, series.shape, series.axes, band_axis, shifts))
    if not scans:
        # Give a useful metadata error rather than treating time or channels as spectra.
        _tiff_axis(tif.series[0])
    return scans


def list_scans(path):
    """Read available CRS scan names/shapes/ranges without loading pixel arrays."""
    path = Path(path)
    if path.suffix.lower() == ".lif":
        with _open_lif(path) as lif:
            scans = _lif_scans(lif)
    else:
        import tifffile
        with tifffile.TiffFile(path) as tif:
            scans = _tiff_scans(tif)
    if not scans:
        _choose_scan(scans, None)
    return scans


def load_lif(path, series=None):
    with _open_lif(path) as lif:
        scan = _choose_scan(_lif_scans(lif), series)
        image = lif.images[int(scan["id"]) - 1]
        shifts = _lif_axis(image)
        obj = _as_raman_object(image.asarray(), image.dims, "Λ", shifts)
    print(f"Leica scan: {scan['name']} ({obj.shape}, {scan['bands']} bands).", flush=True)
    return obj


def _tiff_layer(tif, image, z_index):
    """Read just the selected layer's pages, including interleaved wavelength/Z exports."""
    if "Z" not in image.axes or not 0 <= z_index < image.shape[image.axes.index("Z")]:
        raise ValueError(f"Invalid Z layer: {z_index + 1}.")
    z_axis = image.axes.index("Z")
    page = image.pages[0]
    leading_shape = image.shape[:-len(page.shape)]
    if (z_axis < len(leading_shape) and image.shape[len(leading_shape):] == page.shape
            and int(np.prod(leading_shape)) == len(image.pages)):
        pages = np.arange(len(image.pages)).reshape(leading_shape)
        selected = np.take(pages, z_index, axis=z_axis).reshape(-1)
        shape = image.shape[:z_axis] + image.shape[z_axis + 1:]
        data = tif.asarray(key=selected.tolist(), series=image).reshape(shape)
    else:
        data = np.take(image.asarray(), z_index, axis=z_axis)
    return data, image.axes.replace("Z", "")


def load_tiff(path, series=None, z_index=None):
    import ramanspy as rp
    import tifffile

    with tifffile.TiffFile(path) as tif:
        if not tif.is_ome and tif.pages[0].tags.get(PRIVATE_METADATA_TAG) is None:
            # Preserve the CLI's existing convention for generic TIFF arrays.
            data = tif.asarray()
            return rp.SpectralContainer(data, np.arange(data.shape[-1]))
        scan = _choose_scan(_tiff_scans(tif), series)
        image = tif.series[int(scan["id"]) - 1]
        shifts, band_axis, _ = _tiff_axis(image, _ome_raman_metadata(tif).get(int(scan["id"]) - 1))
        data, axes = ((image.asarray(), image.axes) if z_index is None
                      else _tiff_layer(tif, image, z_index))
        obj = _as_raman_object(data, axes, band_axis, shifts)
    print(f"Leica scan: {scan['name']} ({obj.shape}, {scan['bands']} bands).", flush=True)
    return obj
