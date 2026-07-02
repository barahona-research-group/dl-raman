import ramanspy as rp

from . import utils


PREPROCESSING_PIPELINE = rp.preprocessing.Pipeline([
    rp.preprocessing.misc.Cropper(region=(300, None)),
    rp.preprocessing.despike.WhitakerHayes(kernel_size=3, threshold=6),
    rp.preprocessing.denoise.Whittaker(lam=1e3, d=3),
    rp.preprocessing.baseline.ASLS(lam=1e5),
    rp.preprocessing.normalise.Vector(pixelwise=False)
])


def preprocess(scan, *, seed=None):
    utils.set_seed(seed)

    scan_preprocessed = PREPROCESSING_PIPELINE.apply(scan)
    
    return scan_preprocessed
