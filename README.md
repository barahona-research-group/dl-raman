# 🔬 Deep Learning-Enhanced Raman Microspectroscopy

This repository provides an implementation of the Raman imaging pipeline described in [Georgiev et al., Science Advances, 2026](https://doi.org/10.1126/sciadv.aec5080).

⚡ **Purpose:** Extract chemical components and their spatial maps from hyperspectral Raman imaging data.  

💡 **How:** Using blind, unsupervised hyperspectral unmixing via physics-constrained autoencoder neural networks.  

🚀 **Quick Start:** Install locally and use the provided [GUI](#option-2-run-locally-via-guicli-recommended) or [CLI](#option-2-run-locally-via-guicli-recommended) tools (recommended), or run on [Google Colab](#option-1-run-on-google-colab).


---

### Option 1: Run on Google Colab

The fastest way to explore the workflow is the **standalone Colab notebook**:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/barahona-research-group/dl-raman/blob/main/colab/Deep_learning_enhanced_Raman_microspectroscopy.ipynb)

⚠️ **Note:** Uploading large files in Google Colab can be slow and unreliable. For large datasets (e.g. >500 MB–1 GB), we recommend running the pipeline locally using the provided [GUI](#option-2-run-locally-via-guicli-recommended) or [CLI](#option-2-run-locally-via-guicli-recommended) tools.

---

### Option 2: Run locally via GUI/CLI (recommended)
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

The GUI supports WITec `.mat`, Renishaw `.wdf` and RamanSPy `.pkl` files.

<details>
<summary><strong>Option B: Run via CLI</strong></summary>
<br>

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

Supported files include `.npy`, `.tif`/`.tiff`, RamanSPy `.pkl`, WITec `.mat` and Renishaw `.wdf`. At least one input must be Raman imaging data, with shape `(x, y, lambda)` for 2D images or `(x, y, z, lambda)` for 3D volumes. Optional reference spectra can be included as single spectra `(lambda)` or spectral tables `(spectra, lambda)`. For `.npy` and `.tif`/`.tiff` inputs, the spectral dimension must be last.

If a folder is provided, it is searched recursively for supported files. 

⚠️ **If multiple files are loaded, these will be analyzed together using one shared unmixing model.**

#### CLI Parameters

Common settings can be changed from the command line:

```bash
python analyse.py "path/to/data folder" --num-endmembers 10 --epochs 20 --batch-size 64 --output-dir "path/to/results"
```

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

Outputs include PCA plots, unmixing results, saved figures and `params.json`. Spatial abundance maps are saved for imaging inputs.

#### CLI Wavenumber Axis

RamanSPy `.pkl`, WITec `.mat` and Renishaw `.wdf` files should include a wavenumber axis that is parsed automatically. For `.npy` or `.tif`/`.tiff` files, provide a plain text file containing the wavenumber axis:

```bash
python analyse.py "path/to/data folder" --axis "path/to/wavenumber axis.txt"
```

If `--axis` is supplied, it is validated against each loaded dataset and used as the shared spectral axis. Reference spectra must use the same spectral axis as the imaging data.
</details>

<details>
<summary><strong>Preprocessing Pipeline</strong></summary>
<br>

Preprocessing is always run before PCA and unmixing. The default preprocessing steps are defined in `src/preprocessing.py`:

```python
rp.preprocessing.misc.Cropper(region=(300, None))
rp.preprocessing.despike.WhitakerHayes(kernel_size=3, threshold=6)
rp.preprocessing.denoise.Whittaker(lam=1e3, d=3)
rp.preprocessing.baseline.ASLS(lam=1e5)
rp.preprocessing.normalise.Vector(pixelwise=False)
```

To customize preprocessing, edit the `PREPROCESSING_PIPELINE` object in `src/preprocessing.py` before running the analysis.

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
