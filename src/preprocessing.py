import ramanspy as rp

from . import utils
from .preprocessing_settings import resolve_preprocessing_settings


def build_pipeline(settings=None, *, normalise=True):
    settings = resolve_preprocessing_settings(settings)
    stages = []
    if settings["crop"]:
        stages.append(rp.preprocessing.misc.Cropper(region=(settings["crop_min"], settings["crop_max"])))
    if settings["despike"]:
        stages.append(rp.preprocessing.despike.WhitakerHayes(
            kernel_size=settings["despike_kernel"], threshold=settings["despike_threshold"]))
    if settings["smooth"]:
        stages.append(rp.preprocessing.denoise.Whittaker(lam=settings["smooth_lam"], d=3))
    if settings["baseline"]:
        stages.append(rp.preprocessing.baseline.ASLS(lam=settings["baseline_lam"]))
    if normalise:
        stages.append(rp.preprocessing.normalise.Vector(pixelwise=False))
    return rp.preprocessing.Pipeline(stages)


# Preserve the standalone helper's original normalization behavior. The analysis
# runner normalizes once across the full collection instead.
PREPROCESSING_PIPELINE = build_pipeline()


def preprocess(scan, *, seed=None, settings=None):
    utils.set_seed(seed)

    pipeline = PREPROCESSING_PIPELINE if settings is None else build_pipeline(settings)
    scan_preprocessed = pipeline.apply(scan)
    
    return scan_preprocessed
