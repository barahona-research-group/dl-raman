import argparse
import fnmatch
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.preprocessing_settings import resolve_preprocessing_settings
from src.spectral_data import measured_spectra


SUPPORTED_DATA_EXTENSIONS = {".npy", ".tif", ".tiff", ".lif", ".pkl", ".mat", ".wdf"}
CODE_DIR = Path(__file__).resolve().parent


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the deep learning-enhanced Raman microspectroscopy pipeline locally.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input Raman data files or folders. Supported files: .npy, .tif/.tiff (including Leica OME-TIFF), .lif, .pkl, .mat, .wdf.",
    )
    parser.add_argument(
        "--axis",
        help="Optional shared spectral axis file (.npy, .txt, .csv).",
    )
    parser.add_argument("--leica-series", help="Leica scan name or original 1-based series index. Required when a file contains multiple wavelength scans.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Parent directory where <experiment_name>_<timestamp> is created. Defaults to the folder containing analyse.py.",
    )
    parser.add_argument("--experiment-name", default="experiment", help="Prefix for the default output folder.")
    parser.add_argument("--num-endmembers", type=int, default=10, help="Number of endmembers to unmix.")
    parser.add_argument("--method", choices=["neural", "vca-nnls"], default="neural", help="Unmixing method: neural autoencoder or VCA followed by NNLS.")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument(
        "--loss",
        choices=["MSE", "SAD", "MSE_SAD", "COSINE"],
        default="MSE_SAD",
        help="Training loss.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--vca-init", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--max-vca-spectra",
        type=int,
        default=100_000,
        help="Maximum number of spectra used for VCA initialization (default: 100000).",
    )
    parser.add_argument("--use-bias", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--learning-rate-decay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-preprocessing", action="store_true", help="Skip cropping, despiking, smoothing and baseline correction; still apply global vector normalization across all loaded spectra.")
    parser.add_argument("--skip-pca", action="store_true", help="Skip PCA analysis and the explained-variance plot.")
    parser.add_argument("--verbose", type=int, default=1, help="TensorFlow training verbosity.")
    parser.add_argument("--save-raw", action="store_true", help="Save parsed raw input data.")
    parser.add_argument("--save-preprocessed", action="store_true", help="Save preprocessed spectra (ignored when preprocessing is skipped).")
    parser.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True, help="Include subfolders when loading a directory.")
    parser.add_argument("--file-pattern", default="*", help="Filename filter for directory inputs, for example '*.pkl'.")
    parser.add_argument("--inference-batch-size", type=int, default=256, help="Batch size for abundance prediction, independent of training.")
    parser.add_argument("--plot-quality", choices=["none", "preview", "publication"], default="preview", help="Saved plots: none, 150 DPI preview, or 600 DPI publication.")
    parser.add_argument("--model", help="Optional saved model.weights.h5 file. Skips training and uses its matching model.json.")
    return parser.parse_args(argv)


def _discover_files(inputs, *, recursive=True, pattern="*"):
    files = []
    for value in inputs:
        path = Path(value).expanduser()
        if path.is_dir():
            files.extend(
                sorted(
                    p for p in (path.rglob("*") if recursive else path.glob("*"))
                    if p.is_file() and p.suffix.lower() in SUPPORTED_DATA_EXTENSIONS
                    and fnmatch.fnmatchcase(p.name.lower(), pattern.lower())
                )
            )
        elif path.is_file() and path.suffix.lower() in SUPPORTED_DATA_EXTENSIONS:
            files.append(path)
        elif path.is_file():
            raise ValueError(f"Unsupported input file type: {path}")
        else:
            raise FileNotFoundError(f"Input not found: {path}")

    unique_files = []
    seen = set()
    for path in files:
        resolved = path.resolve()
        if resolved not in seen:
            unique_files.append(path)
            seen.add(resolved)

    if not unique_files:
        raise ValueError("No supported Raman data files were found.")
    return unique_files


def _load_axis(axis_path):
    import numpy as np

    if axis_path is None:
        return None

    path = Path(axis_path).expanduser()
    ext = path.suffix.lower()
    if ext == ".npy":
        axis = np.load(path)
    elif ext in {".txt", ".csv"}:
        axis = np.loadtxt(path, delimiter="," if ext == ".csv" else None)
    else:
        raise ValueError("Spectral axis must be a .npy, .txt, or .csv file.")

    axis = np.asarray(axis).squeeze()
    if axis.ndim != 1:
        raise ValueError("Spectral axis must be one-dimensional.")
    return axis


def _load_raman_object(path, *, leica_series=None, z_index=None):
    import numpy as np
    import ramanspy as rp

    ext = path.suffix.lower()
    if ext == ".npy":
        data = np.load(path)
        spectral_axis = np.arange(data.shape[-1])
        return rp.SpectralContainer(data, spectral_axis)

    if ext in {".tif", ".tiff"}:
        from src.leica import load_tiff
        return load_tiff(path, series=leica_series, z_index=z_index)

    if ext == ".lif":
        from src.leica import load_lif
        return load_lif(path, series=leica_series)

    if ext == ".pkl":
        return rp.SpectralContainer.load(str(path))

    if ext == ".mat":
        return rp.load.witec(str(path))

    if ext == ".wdf":
        for loader_name in ("renishaw", "wdf"):
            loader = getattr(rp.load, loader_name, None)
            if loader is not None:
                return loader(str(path))
        raise RuntimeError(
            "Loading .wdf files requires a RamanSPy version with a Renishaw/WDF loader."
        )

    raise ValueError(f"Unsupported input file type: {path}")


def _is_imaging_object(spectral_object):
    return len(spectral_object.spectral_data.shape) in {3, 4}


def _as_2d_spectral_data(spectral_object):
    return measured_spectra(spectral_object)


def _normalise_global_vector(spectral_objects):
    """Divide all spectra by one shared maximum L2 norm, without stacking scans."""
    import numpy as np

    largest_norm = 0.0
    for obj in spectral_objects:
        spectra = _as_2d_spectral_data(obj)
        for start in range(0, len(spectra), 8192):
            block = np.asarray(spectra[start:start + 8192], dtype=np.float64)
            largest_norm = max(largest_norm, float(np.linalg.norm(block, axis=-1).max()))
    if largest_norm > 0:
        for obj in spectral_objects:
            np.divide(obj.spectral_data, np.float64(largest_norm), out=obj.spectral_data)
    return largest_norm


def _validate_raman_object(spectral_object, path):
    import numpy as np

    data_shape = spectral_object.spectral_data.shape
    if len(data_shape) not in {1, 2, 3, 4}:
        raise ValueError(
            f"{path} is not a supported Raman dataset. Expected shape "
            "(wavenumbers), (spectra, wavenumbers), "
            "(x, y, wavenumbers), or (x, y, z, wavenumbers), "
            f"but found {data_shape}."
        )
    if any(size == 0 for size in data_shape):
        raise ValueError(f"{path} contains an empty dataset.")
    axis = np.asarray(spectral_object.spectral_axis)
    if axis.ndim != 1 or len(axis) != data_shape[-1] or not np.isfinite(axis).all():
        raise ValueError(f"{path} has an invalid spectral axis.")
    flat = np.asarray(spectral_object.spectral_data).reshape(-1, data_shape[-1])
    measured = np.ones(len(flat), dtype=bool)
    for start in range(0, len(flat), 8192):
        block = flat[start:start + 8192]
        finite = np.isfinite(block).all(axis=-1)
        # Entirely NaN spectra mark unacquired positions on stitched canvases.
        # Partial NaNs and infinities still indicate invalid measured data.
        if not np.isnan(block[~finite]).all():
            raise ValueError(f"{path} contains partial NaN spectra or infinite intensities.")
        measured[start:start + len(block)] = finite
    if not measured.any():
        raise ValueError(f"{path} contains no measured spectra.")
    spectral_object._measured_mask = None if measured.all() else measured


def _preprocess_measured(spectral_object, pipeline):
    import numpy as np
    import ramanspy as rp

    mask = spectral_object._measured_mask
    if mask is None:
        return pipeline.apply(spectral_object)
    # Run spectral stages only on acquired pixels; restore the same spatial mask.
    measured = rp.SpectralContainer(np.empty((0, len(spectral_object.spectral_axis))),
                                    spectral_object.spectral_axis)
    measured.spectral_data = np.asarray(measured_spectra(spectral_object))
    processed = pipeline.apply(measured)
    shape = spectral_object.spectral_data.shape[:-1] + (len(processed.spectral_axis),)
    restored = np.full(shape, np.nan, dtype=np.float32)
    restored.reshape(-1, shape[-1])[mask] = processed.spectral_data
    spectral_object.spectral_data = restored
    spectral_object.spectral_axis = processed.spectral_axis
    return spectral_object


def _validate_options(args):
    method = getattr(args, "method", "neural")
    if method not in {"neural", "vca-nnls"}:
        raise ValueError("Select Neural network or VCA + NNLS.")
    if method == "vca-nnls" and getattr(args, "model", None):
        raise ValueError("Saved neural models are only used with the Neural network method.")
    names = ("num_endmembers", "max_vca_spectra", "inference_batch_size")
    if method == "neural":
        names += ("epochs", "batch_size")
    for name in names:
        value = getattr(args, name, 256 if name == "inference_batch_size" else None)
        if value is None and name == "max_vca_spectra":
            continue
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name.replace('_', ' ').capitalize()} must be a positive whole number.")
    if method == "neural" and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        raise ValueError("Learning rate must be a positive finite number.")
    if not 0 <= args.seed < 2**32:
        raise ValueError("Seed must be between 0 and 4294967295.")
    if (method == "vca-nnls" or args.vca_init) and not getattr(args, "model", None) and args.max_vca_spectra is not None and args.max_vca_spectra < args.num_endmembers:
        raise ValueError("Max VCA spectra must be at least the endmember count.")
    if method == "neural" and args.loss not in {"MSE", "SAD", "MSE_SAD", "COSINE"}:
        raise ValueError("Select a supported loss function.")
    if getattr(args, "plot_quality", "preview") not in {"none", "preview", "publication"}:
        raise ValueError("Select a supported plot quality.")
    args.preprocessing_settings = resolve_preprocessing_settings(getattr(args, "preprocessing_settings", None))


def _read_model_config(model_path):
    path = Path(model_path).expanduser().resolve()
    if not path.is_file() or not path.name.endswith(".weights.h5"):
        raise ValueError("Select a saved .weights.h5 model file.")
    config_path = path.with_name("model.json")
    if not config_path.is_file():
        raise ValueError("The saved weights need model.json in the same folder.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not all(key in config for key in ("num_endmembers", "use_bias", "spectral_axis")):
        raise ValueError("The saved model configuration is incomplete.")
    return config


def _apply_axis_if_needed(spectral_object, axis, path):
    import ramanspy as rp

    if axis is None:
        return spectral_object

    data_dim = spectral_object.spectral_data.shape[-1]
    if data_dim != len(axis):
        raise ValueError(
            f"Spectral axis length mismatch for {path}: data has {data_dim}, axis has {len(axis)}."
        )
    return rp.SpectralContainer(spectral_object.spectral_data, axis)


def _check_spectral_axes_match(spectral_objects, input_files, *, rtol=1e-5, atol=1e-6):
    import numpy as np

    reference_axis = np.asarray(spectral_objects[0].spectral_axis).squeeze()
    reference_file = input_files[0]

    for spectral_object, path in zip(spectral_objects[1:], input_files[1:]):
        axis = np.asarray(spectral_object.spectral_axis).squeeze()
        if axis.shape != reference_axis.shape:
            raise ValueError(
                "Spectral axes do not match: "
                f"{path} has {axis.size} points, but {reference_file} has {reference_axis.size} points."
            )
        if not np.allclose(axis, reference_axis, rtol=rtol, atol=atol):
            raise ValueError(
                "Spectral axes do not match: "
                f"{path} differs from {reference_file}."
            )

    print(f"Spectral axes match across {len(spectral_objects)} file(s).")


def _summarise_input_types(spectral_objects):
    imaging_count = sum(_is_imaging_object(spectral_object) for spectral_object in spectral_objects)
    reference_count = len(spectral_objects) - imaging_count
    print(
        f"Input types: {imaging_count} imaging file(s), "
        f"{reference_count} reference/non-imaging file(s)."
    )


def _normalise_collection(value):
    return value if isinstance(value, list) else [value]


def _loss_from_name(name):
    import tensorflow as tf

    from src import losses

    if name == "MSE":
        return tf.losses.MeanSquaredError()
    if name == "SAD":
        return losses.SAD
    if name == "MSE_SAD":
        return losses.MSE_SAD(beta1=1e4, beta2=1)
    if name == "COSINE":
        return losses.COSINE
    raise ValueError(f"Unsupported loss: {name}")


def _safe_stem(path):
    return path.stem.replace(" ", "_")


def _input_labels(paths, scans=None):
    labels = []
    for index, path in enumerate(paths, start=1):
        label = f"{index:03d}_{_safe_stem(path)}"
        scan = scans[index - 1] if scans else {}
        if scan.get("scan_name"):
            label += "_" + "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in scan["scan_name"])
        if scan.get("z_index") is not None:
            label += f"_Z{scan['z_index'] + 1:03d}"
        labels.append(label)
    return labels


def run(args, progress=None):
    _validate_options(args)
    import matplotlib

    matplotlib.use("Agg")
    import numpy as np
    from src import utils

    def report(message, current=None, total=None):
        print(message, flush=True)
        if progress:
            progress(message, current, total)

    method = getattr(args, "method", "neural")
    model_path = getattr(args, "model", None)
    model_config = _read_model_config(model_path) if model_path else None
    if model_config:
        args.num_endmembers = model_config["num_endmembers"]
        args.use_bias = model_config["use_bias"]
    skip_preprocessing = getattr(args, "skip_preprocessing", False)
    preprocessing_settings = resolve_preprocessing_settings(args.preprocessing_settings, skip=skip_preprocessing)
    save_preprocessed = args.save_preprocessed and not skip_preprocessing
    plot_quality = getattr(args, "plot_quality", "preview")
    plot_dpi = 600 if plot_quality == "publication" else 150
    inference_batch_size = getattr(args, "inference_batch_size", 256)
    if not skip_preprocessing:
        from src import preprocessing
        preprocessing_pipeline = preprocessing.build_pipeline(preprocessing_settings, normalise=False)

    input_files = _discover_files(
        args.inputs, recursive=getattr(args, "recursive", True),
        pattern=getattr(args, "file_pattern", "*"),
    )
    input_scans = getattr(args, "input_scans", None) or [{"path": str(path)} for path in input_files]
    input_files = [Path(scan["path"]).expanduser() for scan in input_scans]
    input_names = [scan.get("name", path.name) for scan, path in zip(input_scans, input_files)]
    input_labels = _input_labels(input_files, input_scans)
    axis = _load_axis(args.axis)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base_output_dir = Path(args.output_dir).expanduser() if args.output_dir else CODE_DIR
    output_dir = base_output_dir / f"{args.experiment_name}_{timestamp}"
    raw_dir = output_dir / "Raw data"
    preprocessed_dir = output_dir / "Preprocessed data"
    analysis_dir = output_dir / "Analysis data"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    if progress:
        progress("Loading data...", 0, len(input_files), output_dir=str(output_dir))
    report(f"Found {len(input_scans)} input scan(s) in {len(set(input_files))} file(s).")
    report("Method: VCA + NNLS." if method == "vca-nnls" else "Method: Neural network.")
    report(f"Saving outputs to: {output_dir}")
    if skip_preprocessing:
        report("Skipping cropping, despiking, smoothing and baseline correction; keeping global vector normalization.")
        if args.save_preprocessed:
            report("Save preprocessed data ignored because preprocessing is skipped.")

    utils.set_seed(args.seed)
    processed_objects = []
    reference_axis = None
    # LIF layers share one read. TIFF layers can be read directly by page.
    volume_cache = {}
    volume_uses = Counter((str(path.resolve()), scan.get("series", getattr(args, "leica_series", None)))
                          for path, scan in zip(input_files, input_scans) if scan.get("z_index") is not None)
    for index, (path, label) in enumerate(zip(input_files, input_labels)):
        scan = input_scans[index]
        report(f"Loading {index + 1}/{len(input_files)}: {input_names[index]}", index, len(input_files))
        leica_series = scan.get("series", getattr(args, "leica_series", None))
        z_index = scan.get("z_index")
        if z_index is None or path.suffix.lower() in {".tif", ".tiff"}:
            spectral_object = _load_raman_object(path, leica_series=leica_series, z_index=z_index)
        else:
            import ramanspy as rp
            key = (str(path.resolve()), leica_series)
            if key not in volume_cache:
                volume_cache[key] = _load_raman_object(path, leica_series=leica_series)
            volume = volume_cache[key]
            if volume.spectral_data.ndim != 4 or not 0 <= z_index < volume.spectral_data.shape[2]:
                raise ValueError(f"Invalid Z layer for {path.name}: {z_index + 1}.")
            spectral_object = rp.SpectralImage(volume.spectral_data[:, :, z_index, :], volume.spectral_axis)
            volume_uses[key] -= 1
            if volume_uses[key] == 0:
                del volume_cache[key]
            del volume
        spectral_object = _apply_axis_if_needed(spectral_object, axis, path)
        _validate_raman_object(spectral_object, path)
        if spectral_object._measured_mask is not None:
            report(f"Excluding {(~spectral_object._measured_mask).sum():,} unacquired pixels from analysis.")
        current_axis = np.asarray(spectral_object.spectral_axis)
        if reference_axis is None:
            reference_axis = current_axis.copy()
        elif current_axis.shape != reference_axis.shape or not np.allclose(current_axis, reference_axis, rtol=1e-5, atol=1e-6):
            raise ValueError(f"Spectral axes do not match: {input_names[index]} ({path.name}) differs from "
                             f"{input_names[0]} ({input_files[0].name}). Select scans with matching Raman shift ranges.")
        if args.save_raw:
            utils.save_rp_object(spectral_object, "raw", folder=raw_dir / label)
        if not skip_preprocessing:
            report(f"Preprocessing {index + 1}/{len(input_files)}: {input_names[index]}", index, len(input_files))
            selected_axis = current_axis
            if preprocessing_settings["crop"]:
                lower, upper = preprocessing_settings["crop_min"], preprocessing_settings["crop_max"]
                if lower is not None:
                    selected_axis = selected_axis[selected_axis >= lower]
                if upper is not None:
                    selected_axis = selected_axis[selected_axis <= upper]
            required_bands = (4 if preprocessing_settings["smooth"] else 3 if preprocessing_settings["baseline"]
                              else 2 if preprocessing_settings["despike"] else 1)
            if selected_axis.size < required_bands:
                raise ValueError(f"Preprocessing {input_names[index]} needs at least {required_bands} spectral points. "
                                 "Adjust the crop range or disable stages in Preprocessing settings.")
            spectral_object = _preprocess_measured(spectral_object, preprocessing_pipeline)
        spectral_object.spectral_data = np.asarray(spectral_object.spectral_data, dtype=np.float32, order="C")
        _validate_raman_object(spectral_object, path)
        processed_objects.append(spectral_object)
    del spectral_object

    report("Applying global vector normalization across all selected spectra...")
    global_normalisation_norm = _normalise_global_vector(processed_objects)
    report(f"Shared maximum spectrum norm: {global_normalisation_norm:.8g}.")
    if save_preprocessed:
        for spectral_object, label in zip(processed_objects, input_labels):
            utils.save_rp_object(spectral_object, "preprocessed", folder=preprocessed_dir / label)

    _summarise_input_types(processed_objects)
    input_types = ["imaging" if _is_imaging_object(obj) else "reference" for obj in processed_objects]
    if "imaging" not in input_types:
        raise ValueError("At least one Raman image or volume is required; reference spectra cannot be the only inputs.")
    _check_spectral_axes_match(processed_objects, input_files)
    processed_axis = processed_objects[0].spectral_axis
    total_spectra = sum(len(_as_2d_spectral_data(obj)) for obj in processed_objects)
    uses_vca = method == "vca-nnls" or (not model_path and args.vca_init)
    if uses_vca and (total_spectra < args.num_endmembers or len(processed_axis) < args.num_endmembers):
        raise ValueError("VCA requires at least as many spectra and spectral channels as endmembers.")
    if model_config:
        model_axis = np.asarray(model_config["spectral_axis"])
        if model_axis.shape != processed_axis.shape or not np.allclose(model_axis, processed_axis, rtol=1e-5, atol=1e-6):
            raise ValueError("The input spectral axis does not match the trained model. Use the same preprocessing and spectral range.")

    params = {name: getattr(args, name, None) for name in (
        "axis", "num_endmembers", "vca_init", "max_vca_spectra", "loss", "epochs",
        "learning_rate", "batch_size", "verbose", "use_bias", "learning_rate_decay",
        "skip_pca", "save_raw", "seed", "recursive", "file_pattern",
    )}
    params.update(
        inputs=[str(path) for path in input_files], input_labels=input_labels,
        input_types=input_types, output_dir=str(output_dir),
        skip_preprocessing=skip_preprocessing, save_preprocessed=save_preprocessed,
        preprocessing_settings=preprocessing_settings,
        global_normalisation_norm=global_normalisation_norm,
        inference_batch_size=inference_batch_size, plot_quality=plot_quality,
        model=str(model_path) if model_path else None,
        method=method,
        leica_series=getattr(args, "leica_series", None),
        input_scans=input_scans,
    )
    if method == "vca-nnls":
        params["vca_init"] = True
        for name in ("loss", "epochs", "batch_size", "learning_rate", "learning_rate_decay", "use_bias"):
            params[name] = None
    (analysis_dir / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    if method == "neural":
        (analysis_dir / "model.json").write_text(json.dumps({
            "num_endmembers": args.num_endmembers, "use_bias": args.use_bias,
            "spectral_axis": processed_axis.tolist(),
            "preprocessing_settings": preprocessing_settings,
        }, indent=2), encoding="utf-8")

    if not args.skip_pca:
        report("Computing PCA explained variance...")
        spectral_data = (_as_2d_spectral_data(processed_objects[0]) if len(processed_objects) == 1
                         else np.vstack([_as_2d_spectral_data(obj) for obj in processed_objects]))
        _, variance_ratio = utils.pca_explained_variance_plot(
            spectral_data, n_components=min(20, *spectral_data.shape),
            save_path=analysis_dir / "pca_plot.png" if plot_quality != "none" else None,
            show_plot=False,
        )
        np.savetxt(analysis_dir / "pca_explained_variance.txt", variance_ratio)
        del spectral_data

    def save_result(index, abundance_map, endmembers):
        label = input_labels[index]
        report(f"Saving results {index + 1}/{len(input_files)}: {input_names[index]}", index, len(input_files))
        save_to = analysis_dir / label
        if input_types[index] == "imaging":
            utils.save_results(abundance_map, endmembers, processed_axis, save_to=save_to, save_shared=False)
            if plot_quality != "none":
                utils.plot_results(abundance_map, endmembers, processed_axis, save_to=save_to,
                                   show_plot=False, dpi=plot_dpi, include_endmembers=False)
        else:
            save_to.mkdir(parents=True, exist_ok=True)
            np.savetxt(save_to / "reference_abundances.txt", np.asarray(abundance_map))

    if method == "vca-nnls":
        from src.classical import vca_nnls
        _, endmembers = vca_nnls(
            processed_objects, num_endmembers=args.num_endmembers,
            max_vca_spectra=args.max_vca_spectra, seed=args.seed,
            batch_size=inference_batch_size, progress=progress, result_callback=save_result,
        )
    else:
        from src import autoencoder
        _, endmembers = autoencoder.ConvUnmixingAE().apply(
            processed_objects, num_endmembers=args.num_endmembers, epochs=args.epochs,
            seed=args.seed, use_bias=args.use_bias, loss=_loss_from_name(args.loss),
            batch_size=args.batch_size, verbose=args.verbose, learning_rate=args.learning_rate,
            learning_rate_decay=args.learning_rate_decay, vca_init=args.vca_init,
            max_vca_spectra=getattr(args, "max_vca_spectra", 100_000),
            inference_batch_size=inference_batch_size, model_path=model_path,
            checkpoint_path=analysis_dir / "model.weights.h5", progress=progress,
            result_callback=save_result,
        )
    report("Saving shared endmember spectra...")
    np.savetxt(analysis_dir / "endmembers.txt", endmembers)
    np.savetxt(analysis_dir / "wavenumber_axis.txt", processed_axis)
    if plot_quality != "none":
        utils.plot_endmembers(endmembers, processed_axis, save_to=analysis_dir, dpi=plot_dpi)
    report(f"Done. Results saved in: {output_dir}", 1, 1)
    return output_dir


def main(argv=None):
    args = _parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
