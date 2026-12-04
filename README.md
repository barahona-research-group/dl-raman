# 🔬 Deep Learning-Enhanced Raman Microspectroscopy

This repository provides an implementation of the Raman imaging pipeline described in [Georgiev et al., Science Advances, 2026](https://doi.org/10.1126/sciadv.aec5080).

⚡ **Purpose:** Extract chemical components and their spatial maps from hyperspectral Raman imaging data.  

💡 **How:** Blind, unsupervised hyperspectral unmixing using physics-constrained autoencoder neural networks or VCA followed by nonnegative least squares (NNLS).  

🚀 **Quick Start:** Follow the installation steps below, then run the [GUI](#option-a-run-via-gui) or [CLI](#option-b-run-via-cli).


---

### Run locally

⚠️ **Note:** Requires Python. All processing is performed locally, so your data remains on your machine.

![GUI screenshot](gui.png)

To run the pipeline locally, follow the steps below. 

<details>
<summary><strong>1. Download the Code</strong></summary>
<br>

**Option A: Using Git**

Open a terminal and run the following commands:

```bash
git clone https://github.com/barahona-research-group/dl-raman.git
cd dl-raman
```

**Option B: Without Git**

Download the repository ZIP from GitHub, unzip it, then open a terminal in the extracted `dl-raman` folder.

</details>

<details>
<summary><strong>2. Create Python Environment</strong></summary>
<br>

Create and activate a clean Python environment. If Python is not installed, download it from [python.org](https://www.python.org/) before continuing.

**On macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**On Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**On Windows Command Prompt:**

```bat
py -m venv .venv
.venv\Scripts\activate
```

</details>

<details>
<summary><strong>3. Install Dependencies</strong></summary>
<br>

With the environment activated:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If installation fails while building `cvxopt`, try installing its pre-built wheel first:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install "cvxopt==1.3.2" --only-binary=:all:
python -m pip install -r requirements.txt
```

</details>

<details>
<summary><strong>4. Run the Pipeline</strong></summary>
<br>

Once the setup is complete, simply activate the environment (e.g. `source .venv/bin/activate` on macOS/Linux; see Step 2) and run the pipeline as needed.

#### Option A: Run via GUI

Run the pipeline using the provided graphical user interface (GUI):

```bash
python gui.py
```

This starts a local server and opens the interface in your browser. Use **Select Files** to choose one or more files, adjust the analysis parameters and run the pipeline.

Choose **Neural network** (default) for autoencoder unmixing, or **VCA + NNLS** to extract endmembers with VCA and fit nonnegative abundances without neural-network training.

Under **Advanced**, **Include PCA analysis** is unchecked by default. Enable it to compute PCA explained variance; a plot is also saved when plots are enabled.

The GUI supports WITec (`.mat`), Leica CRS (`.lif`, `.ome.tif`, `.ome.tiff`), Renishaw (`.wdf`), and RamanSPy (`.pkl`) files.

**Select Files** opens a standard file picker on macOS, Windows and Linux. Select multiple files at once, or click it again to add files from another location. Duplicate files are ignored.

For Leica SRS/CARS files, wavelength scans and the fixed laser line are read from metadata and converted to Raman shift automatically. Each acquisition appears as a separate scan row. For 3D data, each Z layer appears separately, matching the WITec layer-file workflow. Remove unwanted scans/layers with the **×** button before running; ordinary single-wavelength images are excluded. Results are saved separately for each selected row, with the acquisition name and Z index in the output folder name. Scans loaded together must have matching Raman shift axes.

Leica OME-TIFF exports can store the wavelength/laser metadata in private TIFF tag 65000, or explicit Raman shifts as a `wavenumbers_cm1` array in the OME Image Description JSON (with spectral channels on the C axis). Both are read automatically. Selected TIFF Z layers are read separately without loading the whole volume. Entirely NaN spectra on stitched canvases are excluded from preprocessing, normalization, PCA and unmixing; their abundance pixels remain NaN. Measured zeros are kept. Scans with multiple detector channels or time points must be exported separately. Loading does not perform CARS phase retrieval or instrument corrections. The default preprocessing is intended for spontaneous Raman; SRS/CARS may require different preprocessing. **Skip preprocessing** bypasses that preset while retaining global vector normalization across all selected spectra.

#### Option B: Run via CLI

You can also run the pipeline from the command line using the provided command line interface (CLI):

```bash
# One file
python analyse.py "path/to/raman file.npy"

# Several files
python analyse.py "path/to/file 1.npy" "path/to/file 2.tiff" "path/to/file 3.pkl" "path/to/file 4.wdf"

# All files in a directory
python analyse.py "path/to/data folder"
```

#### CLI Input

Supported files include `.npy`, `.tif`/`.tiff` (including Leica OME-TIFF), Leica `.lif`, RamanSPy `.pkl`, WITec `.mat` and Renishaw `.wdf`. At least one input must be Raman imaging data, with shape `(x, y, lambda)` for 2D images or `(x, y, z, lambda)` for 3D volumes. Optional reference spectra can be included as single spectra `(lambda)` or spectral tables `(spectra, lambda)`. For `.npy` and generic non-OME `.tif`/`.tiff` inputs, the spectral dimension must be last. Leica axes are arranged automatically from metadata.

For a LIF containing several scans, select one by its name or original 1-based series index:

```bash
python analyse.py "path/to/scan.lif" --leica-series Series001 --skip-preprocessing
```

If a folder is provided, it is searched recursively for supported files. 

⚠️ **If multiple files are loaded, these will be analyzed together using one shared unmixing model.**

#### CLI Parameters

Common settings can be changed from the command line:

```bash
python analyse.py "path/to/data folder" --num-endmembers 10 --epochs 20 --batch-size 64 --output-dir "path/to/results"
```

To use VCA + NNLS instead of the neural network:

```bash
python analyse.py "path/to/data folder" --method vca-nnls --num-endmembers 10
```

PCA explained-variance analysis is enabled by default in the CLI. Add `--skip-pca` to skip it.

To also save parsed raw data and preprocessed spectra:

```bash
python analyse.py "path/to/data folder" --save-raw --save-preprocessed
```

For all available options:

```bash
python analyse.py --help
```

#### CLI Outputs

By default, results are saved in a new folder next to `analyse.py`. The folder name uses `--experiment-name` (`experiment` by default) plus a timestamp, for example `experiment_20260618_153000`. Use `--output-dir` to choose where this results folder is created.

Outputs include unmixing results and `params.json`, with figures and PCA results according to the selected options. Spatial abundance maps are saved for imaging inputs.

#### CLI Wavenumber Axis

RamanSPy `.pkl`, WITec `.mat`, Renishaw `.wdf` and supported Leica files include metadata used to parse the wavenumber axis automatically. For `.npy` or generic non-OME `.tif`/`.tiff` files, provide a plain text file containing the wavenumber axis:

```bash
python analyse.py "path/to/data folder" --axis "path/to/wavenumber axis.txt"
```

If `--axis` is supplied, it is validated against each loaded dataset and used as the shared spectral axis. Reference spectra must use the same spectral axis as the imaging data.

<details>
<summary><strong>Preprocessing Pipeline</strong></summary>
<br>

Above **Advanced**, click **Settings…** beside **Skip preprocessing** to enable or disable individual stages and adjust their main parameters. Changes apply to every selected scan. **Reset defaults** restores the original stage settings; **Cancel** discards edits. A **Custom** indicator appears when you change the defaults.

The algorithms and their order stay fixed. The default stages are:

```python
rp.preprocessing.misc.Cropper(region=(300, None))
rp.preprocessing.despike.WhitakerHayes(kernel_size=3, threshold=6)
rp.preprocessing.denoise.Whittaker(lam=1e3, d=3)
rp.preprocessing.baseline.ASLS(lam=1e5)
```

You can change crop bounds (leave either bound blank for the full available range), spike threshold and kernel size, smoothing strength, and baseline strength. Other algorithm parameters retain their defaults.

Global vector normalization is always applied after the enabled stages: every spectrum is divided by the largest L2 spectrum norm across all selected scans, Z layers and reference spectra. This uses one shared divisor, preserving their relative intensities. **Skip preprocessing** (CLI: `--skip-preprocessing`) bypasses all four stages and keeps this normalization. All-zero inputs remain zero.

The applied settings are recorded as `preprocessing_settings` and the divisor as `global_normalisation_norm` in `params.json`. **Save preprocessed data** exports the spectra after global normalization.

</details>

</details>

<details>
<summary><strong>5. Deactivate Environment</strong></summary>
<br>

When finished, deactivate the environment:

```bash
deactivate
```

</details>

---

### Versions

- [Latest release](https://github.com/barahona-research-group/dl-raman/releases/latest)
- [Paper version (v1.0.0)](https://github.com/barahona-research-group/dl-raman/releases/tag/v1.0.0)

---

### Related Publications

This repository provides an implementation of the analysis pipeline described in:

> 📌 **Label-free biochemical imaging and timepoint analysis of neural organoids via deep learning-enhanced Raman microspectroscopy.**  
> Dimitar Georgiev, Ruoxiao Xie, Daniel Reumann, Xiaoyu Zhao, Álvaro Fernández-Galiana, Mauricio Barahona, Molly M. Stevens.  
> Science Advances, 12(33), eaec5080, 2026.
> https://doi.org/10.1126/sciadv.aec5080
> [![](https://img.shields.io/badge/GitHub-Repo-blue?style=flat&logo=github)](https://github.com/barahona-research-group/dl-raman)

This work builds upon our previous research:

> 📌 **Hyperspectral unmixing for Raman spectroscopy via physics-constrained autoencoders.**  
> Dimitar Georgiev, Álvaro Fernández-Galiana, Simon Vilms Pedersen, Georgios Papadopoulos, Ruoxiao Xie, Molly M. Stevens, Mauricio Barahona.  
> PNAS, 121(45), p.e2407439121, 2024.  
> https://doi.org/10.1073/pnas.2407439121
> [![](https://img.shields.io/badge/GitHub-Repo-blue?style=flat&logo=github)](https://github.com/barahona-research-group/raman-unmixing-aes)

> 📌 **RamanSPy: An open-source Python package for integrative Raman spectroscopy data analysis.**  
> Dimitar Georgiev, Simon Vilms Pedersen, Ruoxiao Xie, Álvaro Fernández-Galiana, Molly M. Stevens, Mauricio Barahona.   
> Analytical Chemistry, 96(21), pp.8492-8500, 2024.    
> https://doi.org/10.1021/acs.analchem.4c00383
> [![](https://img.shields.io/badge/GitHub-Repo-blue?style=flat&logo=github)](https://github.com/barahona-research-group/RamanSPy)

⚠️ **If you use this code in your research, please cite our work.**
