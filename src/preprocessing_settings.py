"""Shared preprocessing defaults for the GUI and analysis runner."""

import math


DEFAULT_PREPROCESSING_SETTINGS = {
    "crop": True,
    "crop_min": 300.0,
    "crop_max": None,
    "despike": True,
    "despike_threshold": 6.0,
    "despike_kernel": 3,
    "smooth": True,
    "smooth_lam": 1000.0,
    "baseline": True,
    "baseline_lam": 100000.0,
}
PREPROCESSING_STAGES = ("crop", "despike", "smooth", "baseline")


def resolve_preprocessing_settings(settings=None, *, skip=False):
    if settings is not None and not isinstance(settings, dict):
        raise ValueError("Invalid preprocessing settings.")
    result = dict(DEFAULT_PREPROCESSING_SETTINGS)
    result.update({key: value for key, value in (settings or {}).items() if key in result})
    for key in PREPROCESSING_STAGES:
        if not isinstance(result[key], bool):
            raise ValueError("Preprocessing stages must be enabled or disabled.")
    for key in ("crop_min", "crop_max", "despike_threshold", "despike_kernel", "smooth_lam", "baseline_lam"):
        if not result[key.split("_", 1)[0]]:
            continue
        if key in {"crop_min", "crop_max"} and result[key] in (None, ""):
            result[key] = None
            continue
        try:
            value = float(result[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key.replace('_', ' ').capitalize()} must be a finite number.") from exc
        if not math.isfinite(value):
            raise ValueError(f"{key.replace('_', ' ').capitalize()} must be a finite number.")
        if key not in {"crop_min", "crop_max"} and value <= 0:
            raise ValueError(f"{key.replace('_', ' ').capitalize()} must be positive.")
        if key == "despike_kernel":
            if not value.is_integer():
                raise ValueError("Spike removal kernel size must be a positive whole number.")
            value = int(value)
        result[key] = value
    if result["crop"] and result["crop_min"] is not None and result["crop_max"] is not None and result["crop_min"] >= result["crop_max"]:
        raise ValueError("The maximum Raman shift must be greater than the minimum.")
    if skip:
        for key in PREPROCESSING_STAGES:
            result[key] = False
    return result
