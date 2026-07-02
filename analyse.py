import argparse
import json
from datetime import datetime
from pathlib import Path


SUPPORTED_DATA_EXTENSIONS = {".npy", ".tif", ".tiff", ".pkl", ".mat", ".wdf"}
CODE_DIR = Path(__file__).resolve().parent


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the deep learning-enhanced Raman microspectroscopy pipeline locally.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input Raman data files or folders. Supported files: .npy, .tif/.tiff, .pkl, .mat, .wdf.",
    )
    parser.add_argument(
        "--axis",
        help="Optional shared spectral axis file (.npy, .txt, .csv).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Parent directory where <experiment_name>_<timestamp> is created. Defaults to the folder containing analyse.py.",
    )
    parser.add_argument("--experiment-name", default="experiment", help="Prefix for the default output folder.")
    parser.add_argument("--num-endmembers", type=int, default=10, help="Number of endmembers to unmix.")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument(
        "--loss",
        choices=["MSE", "SAD", "MSE_SAD"],
        default="MSE_SAD",
        help="Training loss.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--vca-init", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-bias", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--learning-rate-decay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-pca", action="store_true", help="Skip PCA analysis and the explained-variance plot.")
    parser.add_argument("--verbose", type=int, default=1, help="TensorFlow training verbosity.")
    parser.add_argument("--save-raw", action="store_true", help="Save parsed raw input data.")
    parser.add_argument("--save-preprocessed", action="store_true", help="Save preprocessed spectra.")
    return parser.parse_args(argv)


def _discover_files(inputs):
    files = []
    for value in inputs:
        path = Path(value).expanduser()
        if path.is_dir():
            files.extend(
                sorted(
                    p for p in path.rglob("*")
                    if p.is_file() and p.suffix.lower() in SUPPORTED_DATA_EXTENSIONS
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
        axis = np.loadtxt(path)
    else:
        raise ValueError("Spectral axis must be a .npy, .txt, or .csv file.")

    axis = np.asarray(axis).squeeze()
    if axis.ndim != 1:
        raise ValueError("Spectral axis must be one-dimensional.")
    return axis


def _load_raman_object(path):
    import numpy as np
    import ramanspy as rp
    import tifffile

    ext = path.suffix.lower()
    if ext == ".npy":
        data = np.load(path)
        spectral_axis = np.arange(data.shape[-1])
        return rp.SpectralContainer(data, spectral_axis)

    if ext in {".tif", ".tiff"}:
        data = tifffile.imread(path)
        spectral_axis = np.arange(data.shape[-1])
        return rp.SpectralContainer(data, spectral_axis)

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
    import numpy as np

    data = np.asarray(spectral_object.flat.spectral_data)
    if data.ndim == 1:
        return data.reshape(1, -1)
    return data


def _validate_raman_object(spectral_object, path):
    data_shape = spectral_object.spectral_data.shape
    if len(data_shape) not in {1, 2, 3, 4}:
        raise ValueError(
            f"{path} is not a supported Raman dataset. Expected shape "
            "(wavenumbers), (spectra, wavenumbers), "
            "(x, y, wavenumbers), or (x, y, z, wavenumbers), "
            f"but found {data_shape}."
        )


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

    from src import autoencoder

    if name == "MSE":
        return tf.losses.MeanSquaredError()
    if name == "SAD":
        return autoencoder.SAD
    if name == "MSE_SAD":
        return autoencoder.MSE_SAD(beta1=1e4, beta2=1)
    raise ValueError(f"Unsupported loss: {name}")


def _safe_stem(path):
    return path.stem.replace(" ", "_")


def _input_labels(paths):
    return [f"{index:03d}_{_safe_stem(path)}" for index, path in enumerate(paths, start=1)]


def run(args):
    import matplotlib

    matplotlib.use("Agg")

    import numpy as np

    from src import autoencoder, preprocessing, utils

    input_files = _discover_files(args.inputs)
    input_labels = _input_labels(input_files)
    axis = _load_axis(args.axis)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_output_dir = Path(args.output_dir).expanduser() if args.output_dir else CODE_DIR
    output_dir = base_output_dir / f"{args.experiment_name}_{timestamp}"
    raw_dir = output_dir / "Raw data"
    preprocessed_dir = output_dir / "Preprocessed data"
    analysis_dir = output_dir / "Analysis data"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(input_files)} input file(s).")
    print(f"Saving outputs to: {output_dir}")

    spectral_objects = []
    for path, label in zip(input_files, input_labels):
        spectral_object = _load_raman_object(path)
        spectral_object = _apply_axis_if_needed(spectral_object, axis, path)
        _validate_raman_object(spectral_object, path)
        spectral_objects.append(spectral_object)

    print(f"Loaded {len(spectral_objects)} file(s).")
    _summarise_input_types(spectral_objects)
    if not any(_is_imaging_object(spectral_object) for spectral_object in spectral_objects):
        raise ValueError(
            "At least one Raman image or volume is required. "
            "Reference spectra can be included alongside imaging data, "
            "but cannot be the only inputs."
        )
    _check_spectral_axes_match(spectral_objects, input_files)

    if args.save_raw:
        for label, spectral_object in zip(input_labels, spectral_objects):
            save_to = raw_dir / label
            utils.save_rp_object(spectral_object, "raw", folder=save_to)

    utils.set_seed(args.seed)
    print("Preprocessing spectra...")
    processed_objects = _normalise_collection(preprocessing.PREPROCESSING_PIPELINE.apply(spectral_objects))
    if args.save_preprocessed:
        for label, spectral_object in zip(input_labels, processed_objects):
            save_to = preprocessed_dir / label
            utils.save_rp_object(spectral_object, "preprocessed", folder=save_to)

    processed_axis = processed_objects[0].spectral_axis

    if not args.skip_pca:
        print("Saving PCA explained-variance plot...")
        spectral_data = np.vstack([_as_2d_spectral_data(s) for s in processed_objects])
        utils.pca_explained_variance_plot(
            spectral_data,
            n_components=min(20, spectral_data.shape[0], spectral_data.shape[1]),
            save_path=analysis_dir / "pca_plot.png",
            show_plot=False,
        )

    params = {
        "inputs": [str(path) for path in input_files],
        "input_labels": input_labels,
        "input_types": [
            "imaging" if _is_imaging_object(spectral_object) else "reference"
            for spectral_object in spectral_objects
        ],
        "axis": args.axis,
        "output_dir": str(output_dir),
        "num_endmembers": args.num_endmembers,
        "vca_init": args.vca_init,
        "loss": args.loss,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "verbose": args.verbose,
        "use_bias": args.use_bias,
        "learning_rate_decay": args.learning_rate_decay,
        "skip_pca": args.skip_pca,
        "save_raw": args.save_raw,
        "save_preprocessed": args.save_preprocessed,
        "seed": args.seed,
    }
    with open(analysis_dir / "params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)

    print("Training autoencoder and unmixing spectra...")
    unmixer = autoencoder.ConvUnmixingAE()
    abundance_maps, endmembers = unmixer.apply(
        processed_objects,
        num_endmembers=args.num_endmembers,
        epochs=args.epochs,
        seed=args.seed,
        use_bias=args.use_bias,
        loss=_loss_from_name(args.loss),
        batch_size=args.batch_size,
        verbose=args.verbose,
        learning_rate=args.learning_rate,
        learning_rate_decay=args.learning_rate_decay,
        vca_init=args.vca_init,
    )

    abundance_maps = _normalise_collection(abundance_maps)
    for label, spectral_object, abundance_map in zip(input_labels, processed_objects, abundance_maps):
        save_to = analysis_dir / label
        if _is_imaging_object(spectral_object):
            utils.save_results(abundance_map, endmembers, processed_axis, save_to=save_to)
            utils.plot_results(abundance_map, endmembers, processed_axis, save_to=save_to, show_plot=False)
        else:
            save_to.mkdir(parents=True, exist_ok=True)
            np.savetxt(save_to / "wavenumber_axis.txt", processed_axis)
            np.savetxt(save_to / "endmembers.txt", endmembers)
            np.savetxt(save_to / "reference_abundances.txt", np.asarray(abundance_map))
            print(f"Skipped spatial abundance map plotting for non-imaging input: {label}")

    print(f"Done. Results saved in: {output_dir}")
    return output_dir


def main(argv=None):
    args = _parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
