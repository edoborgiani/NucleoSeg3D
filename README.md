# NucleoSeg3D

**NucleoSeg3D** is a Jupyter-notebook pipeline for the segmentation and quantification of nuclei, cells and fluorescent markers in 3D (and 2D) microscopy images, built on the Napari ecosystem. It targets researchers in bioimage analysis who need a robust, reproducible workflow for volumetric fluorescence data.

Current version: **v1.6.41** (`NucleoSeg3D_v1.6.41.ipynb`). The LIVE/DEAD notebook is **v1.2.2** (`NucleoSeg3D_LD_v1.2.2.ipynb`). Older notebooks (v1.6.4, v1.6.3) are kept with their own settings.

### What's new in v1.6.41
- **Re-validated settings**: re-tuned on six manually annotated images, each scored as a new image (nuclei mean F1 0.56, F1@0.5 0.77, against 0.43 / 0.69 for the previous tuning round, which had no histogram rule). They are read from `settings/optimal_settings_v1.6.41.json`. See [Validation](#validation).
- **Settings that follow the image quality**: some settings are read off each channel's histogram (background, noise, signal-to-noise ratio) in Cell 8 (`helpers/histogram_adapt.py`). For now this is the nuclei edge fraction: lower in a noisy NUCLEI channel, higher in a clean one. A setting named in `custom_settings` is never changed by these rules.
- **NUCLEI contrast**: the calibrated NUCLEI contrast now uses gamma 1.15 (`nuclei_gamma`) instead of 1.0.
- **Last Z slice kept**: the resampling (Cell 10) repeats the edge voxel instead of padding with zeros (`resample_edge_mode = 'nearest'`), so nuclei at the bottom of a shrunk stack are no longer lost.
- **Cell bodies with their own settings** (Cell 18): the cytoplasm / membrane stains get their own threshold, and every cell is completed by the dim rim of its body (`cyto_grow_um`). These settings (`cyto_*`) were tuned against Cellpose cell bodies of the annotated nuclei.
- Batch mode applies all of the above to every image.

### LIVE/DEAD notebook (`NucleoSeg3D_LD_v1.2.2.ipynb`)
Segments LIVE/DEAD-stained images and calls every cell LIVE, DEAD or UNCLASSIFIED, with the same workflow and the best-scoring validated settings (now v1.6.41).
- **Inputs**: separate LIVE and DEAD images (`input_file_live`, `input_file_dead`, same size and voxel size), or two folders in batch mode (paired in name order).
- **Stain table**: LIVE and DEAD rows, plus optional extra LIVE / DEAD markers (e.g. a Hoechst counterstain as `LIVE_2`) or other stains that are quantified but not part of the call.
- **The call** (`ld_rule = "dead_priority"`): positive for any DEAD marker → DEAD; only LIVE markers → LIVE; neither → UNCLASSIFIED (left out of the viability, LIVE / (LIVE + DEAD)).
- **Bright signal only**: the call markers keep only objects that stand out clearly (`ld_min_brightness`, `ld_min_snr`, `ld_edge_brightness`; set to 0 to turn a test off). These defaults, `min_positive_fraction` and `ld_rule` are experiment choices (Cell 3), not validated values.

> **Disclaimer:** This repository is freely available for use. The associated pipeline is currently being prepared for publication — please contact [Edoardo Borgiani](https://github.com/edoborgiani) for more information on how to use the pipeline or for collaboration enquiries.

## Features
- **2D and 3D images**: a file without a Z stack (or a ROI with a single Z slice) is processed as a 2D image, with sizes reported as areas (µm²) and the 3D-only exports skipped. See [2D images](#2d-images).
- **Interactive stain table**: pick each condition's channel and color from drop-down menus, type the marker names and tick which markers form the cytoplasm (intracellular / membrane). The confirmed table is saved and reused on the next run.
- **Batch mode**: set `input_file` to a folder to process every image in it with the same settings; outputs go to `<folder>_output/<image name>/`.
- **Automatic splitting of touching nuclei and cells**: a built-in watershed first pass, then a size-based refinement that re-splits oversized labels and merges small fragments into their neighbour.
- **Image processing**: normalization, resampling to isotropic voxel size, denoising, contrast, smoothing and equalization (each optional: skip a cell to pass its input on unchanged; re-run from Cell 8 to change which steps run), thresholding, and watershed / StarDist / Cellpose segmentation (3D, or 2D on a 2D image).
- **Interactive ROI selection**: set `interactive_roi = True` to drag a rectangle in a napari window instead of typing pixel coordinates.
- **Validated settings**: the segmentation runs with the best-scoring settings file in `settings/` (`version="best"`, now v1.6.41; see [Validation](#validation)). The NUCLEI contrast, the nucleus size and the settings that depend on the image quality are taken from each image.
- **Calibrated contrast** (Cell 3, default `calibrated_contrast = True`): the marker-channel contrast is picked from each channel's histogram; `False` sets it yourself in napari. A saved `<name_setup>_setup.csv` is reused when `use_setup = True`.
- **Napari integration**: interactive visualization at each processing step.
- **Quantification & export**: per-cell marker statistics (for positive cells and for all cells), spatial and size distributions, Excel reports, per-cell KDE plots and a PDF report, and 3D mesh export (VTK/STL/INP, 3D images only).
- **Helper library** (`helpers/`): all processing, quantification, visualization and export logic lives in Python modules, so the notebook stays short and readable.

## Desktop app (prototype)

Both pipelines also run as a desktop app: nuclei segmentation (v1.6.42) and LIVE/DEAD (LD v1.2.3), in one napari window with a settings panel on the right. Each processing step appears in napari as soon as it is done, so you can watch the image go through normalization, resampling, denoising, contrast, smoothing, equalization, threshold, and then the segmentation results: nuclei, cell bodies, PCM, marker-positive cells and aggregates, or the LIVE / DEAD cells. It uses the same helpers and the same validated settings as the notebooks.

**Download** (no Python needed): get the archive for your system from the [Releases](../../releases) page, unzip it and start `NucleoSeg3D`. The app is not code-signed: on Windows click **More info → Run anyway**; on macOS right-click the app → **Open** the first time.

**Run from source** (in an environment with `install/requirements.txt`, or the lighter `install/requirements-app.txt`):

```bash
python -m app
```

### How to use the app

1. **Analysis**: **Nuclei segmentation** or **LIVE/DEAD**; the rest of the panel follows the choice. **Settings** lists the validated settings of the analysis; the best one (★) is chosen by default. Nuclei: the settings files with their scores on the manual ground truths (★ = best scores). LIVE/DEAD: the LIVE/DEAD settings files (★ = the newest, LD v1.2.3, validated on a LIVE/DEAD ground truth), and LD v1.2.2 (the nuclei settings with the LIVE/DEAD changes, as before). Hover over a version to see its scores.
2. **Image**: choose the file (LIVE/DEAD: also the DEAD image, if it is a separate file) and press **Read file**. The channels, the voxel size and the image size are read from the file (type the voxel size only where the file has none). The ROI is set to the whole image; type a smaller one, or tick **Draw the ROI on the image in napari** and drag the yellow rectangle (X and Y; type the Z range).
3. **Stain table**: as in the notebook (Cell 5). Nuclei: a channel and a marker name per condition, tick **Intracellular** / **Membrane** for the cytoplasm stains. LIVE/DEAD: the LIVE and DEAD channels, each marker **Nuclear** or **Cytoplasmic**, and **Add LIVE stain** for a counterstain such as Hoechst. A table saved before under the same experiment name in the output folder is loaded. Tick **Set the contrast and gamma by hand** to adjust them yourself: the run pauses after the contrast step, every channel appears in napari at its suggested (calibrated or saved) contrast and gamma, you adjust them with napari's layer controls and press **Confirm and continue** (the values are saved in `<experiment>_setup.csv` for the next image).
4. **Segmentation**: nucleus and cell diameter, the method (watershed is the validated one), and the **processing steps** to run (all by default; an unticked step is skipped and passes its input on unchanged, as when a notebook cell is skipped), and **Depth correction** (off in the validated settings: compensates the signal lost with depth before Normalize; the depth profile is saved as `<image>_depth_profile.png`). Nuclei: the **opt-in options** of v1.6.42, off by default and not validated: **Per-depth NUCLEI contrast** for deep stacks whose signal fades with depth (applied only when the stack passes its depth / signal-to-noise test, with a side-view recovery of missed nuclei; needs settings v1.6.42), **Drop nuclei cut by the image border**, and **Second pass for dim nuclei** for a high-background NUCLEI channel (the Results window warns when the signal-to-noise is below 20). LIVE/DEAD: the call, and the bright-signal filter, taken from the LD v1.2.3 settings (one value per localization, each cell judged at its own depth) unless **Set the bright-signal filter by hand** is ticked (LD v1.2.2 always uses the values in the panel). The cell diameter is the XY diameter of a cell body as it looks in the image (validated: 10 µm for LIVE/DEAD).
5. **Run**. **Stop** stops after the step in progress. The results are placed over the ROI in the preview. A **Results** window opens and fills in while the run goes on: the settings used (version, measured nucleus size, values adapted to the histogram), the number of nuclei and cells, the marker positivity (nuclei) or the LIVE / DEAD / UNCLASSIFIED counts and viability with the population table (LIVE/DEAD), the run time and the output files. **Copy all** copies it as tab-separated text (paste into Excel); **Results** in the panel reopens it.

The outputs go to the output folder (default `<image folder>/NucleoSeg3D_output/`): `<image>_segmentation.xlsx` (nuclei) or `<image>_live_dead.xlsx` plus the LIVE/DEAD plots (LIVE/DEAD), `<image>_histograms.xlsx`, the per-nucleus PDF, the marker intensity cloud PNG, the optional VTK/STL/FEA meshes, and `<image>_app_settings.json` (the settings of the run). The stain table and the contrast setup (`<experiment>_stain_dict.json` or `<experiment>_ld_stain_dict.json`, `<experiment>_setup.csv`) are saved there too, so the next image of the same experiment reuses them.

**Prototype limits** (compared with the notebooks): a hand-set NUCLEI (nuclear marker) contrast is kept as set, while the notebooks always replace it with the validated calibrated one; no batch mode; the plots are saved as PNG, not shown; no single-cell VTK export. The packaged app has no Cellpose / StarDist; run from source with `install/requirements.txt` to use them.

**Updates.** The downloaded app contains the code and settings of its build. New code needs a new download: when a newer release changes the app's code (`app/`, `helpers/`, `packaging/`, the app requirements), the app says so at start-up with a link to the release. New **settings files** don't: copy `optimal_settings_v<version>.json` (or `optimal_settings_ld_v<version>.json`) into the settings folder (`<home>/NucleoSeg3D/settings`; **Folder** next to Settings opens it) and press **↻**. The file is listed with its scores, and marked ★ if it scores best. When a release only adds settings files, the app names them in the log instead of asking for a new download. Run from source, every change is used after `git pull`.

**Building the app**: `.github/workflows/build-app.yml` builds it for Windows, macOS (Apple Silicon) and Linux with PyInstaller (`packaging/NucleoSeg3D.spec`), runs a smoke test (both pipelines on a small synthetic image), and attaches the archives to a release when a tag `v*` or `app-v*` is pushed. Locally: `python -m app --smoke-test`, then `pyinstaller packaging/NucleoSeg3D.spec --noconfirm`.

## Repository Structure
```
.
├── NucleoSeg3D_v1.6.41.ipynb        # The NucleoSeg3D notebook (current)
├── NucleoSeg3D_v1.6.4.ipynb         # Previous version (v1.6.4 settings)
├── NucleoSeg3D_v1.6.3.ipynb         # Older version
├── NucleoSeg3D_LD_v1.2.2.ipynb      # The LIVE/DEAD notebook (current)
├── README.md                        # This file
├── app/                             # Desktop app (napari window + settings panel)
│   ├── gui.py                       # The panel, the stain table, the live layers
│   └── pipeline.py                  # The notebook pipeline as a step-by-step generator
├── packaging/                       # PyInstaller spec and launcher of the app
├── .github/workflows/build-app.yml  # Builds the app and attaches it to a release
├── install/
│   ├── requirements.txt             # Python dependencies
│   ├── requirements-app.txt         # Dependencies of the packaged app (no Jupyter / deep learning)
│   └── overrides.txt                # uv --override file (see Prerequisites)
├── settings/
│   ├── optimal_settings_v1.6.41.json # Validated settings of v1.6.41 and their scores
│   └── optimal_settings_v1.6.4.json  # Validated settings of v1.6.4 and their scores
└── helpers/
    ├── __init__.py
    ├── notebook_helpers.py          # Core processing, segmentation, and export functions
    ├── notebook_setup_helpers.py    # Package installation and import loader
    ├── optimal_settings.py          # Loads the validated settings of one version and applies them per image
    ├── optimal_settings_ld.py       # The validated settings applied to the LIVE/DEAD notebook (nuclear markers)
    ├── histogram_adapt.py           # Settings read off each channel's histogram (v1.6.41)
    └── check_speedups.py            # Checks that the faster per-cell steps give the same results
```

## Getting Started

Type (or paste) **one command at a time**, press **Enter**, and wait for it to finish before the next one.

### Prerequisites

- **Python 3.10–3.14** (3.10/3.11 are the most tested; avoid 3.15+). Download from [python.org/downloads](https://www.python.org/downloads/).
  - On **Python 3.14**, StarDist (`trig_stardist`) and `.czi` files are unavailable (no TensorFlow / `aicspylibczi` wheels). Use 3.10–3.13 if you need them.
- **Git**, to download the repository. Download from [git-scm.com/downloads](https://git-scm.com/downloads).
- **[`uv`](https://github.com/astral-sh/uv)** is installed in the steps below. It is used instead of plain `pip` because it is much faster, and because its `--override` flag is needed to install on Python 3.13 (`aicsimageio` pins an `lxml` with no 3.13 wheels). On other versions the flag does nothing, so the same command works everywhere.

### Windows

> **Use PowerShell, not Command Prompt.** Open the Start menu and search for "PowerShell" (dark blue icon with `>_`). The VS Code terminal and Windows Terminal also use PowerShell by default.

1. **Check that Python is installed** — it should print `Python 3.1x.x`:
   ```powershell
   python --version
   ```
   If `python` is not recognized, use the Python Launcher instead: replace `python` with `py -3.11` (or your version) in step 5.

2. **Go to the folder where you want the project** (e.g. Documents):
   ```powershell
   cd $HOME\Documents
   ```

3. **Download the repository:**
   ```powershell
   git clone https://github.com/edoborgiani/NucleoSeg3D.git
   ```

4. **Enter the project folder:**
   ```powershell
   cd NucleoSeg3D
   ```

5. **Create a virtual environment** (an isolated Python for this project):
   ```powershell
   python -m venv .venv
   ```

6. **Activate it** — `(.venv)` appears at the start of the prompt:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
   If you get an error about *running scripts being disabled*, run the command below once, answer `Y`, then repeat step 6:
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```

7. **Install `uv`:**
   ```powershell
   pip install uv
   ```

8. **Install the dependencies** (takes a few minutes):
   ```powershell
   uv pip install -r install/requirements.txt --override install/overrides.txt
   ```

9. **Launch Jupyter** — it opens in your browser:
   ```powershell
   jupyter notebook
   ```

10. **Open the notebook** `NucleoSeg3D_v1.6.41.ipynb` (or `NucleoSeg3D_LD_v1.2.2.ipynb` for LIVE/DEAD images).

**Next time**, open PowerShell in the project folder and repeat only step 6 (activate) and step 9 (launch Jupyter).

---

### macOS

Open the **Terminal** app (Applications → Utilities → Terminal).

1. **Check that Python is installed** — it should print `Python 3.1x.x`:
   ```bash
   python3 --version
   ```

2. **Go to the folder where you want the project** (e.g. Documents):
   ```bash
   cd ~/Documents
   ```

3. **Download the repository:**
   ```bash
   git clone https://github.com/edoborgiani/NucleoSeg3D.git
   ```

4. **Enter the project folder:**
   ```bash
   cd NucleoSeg3D
   ```

5. **Create a virtual environment** (an isolated Python for this project):
   ```bash
   python3 -m venv .venv
   ```

6. **Activate it** — `(.venv)` appears at the start of the prompt:
   ```bash
   source .venv/bin/activate
   ```

7. **Install `uv`:**
   ```bash
   pip install uv
   ```

8. **Install the dependencies** (takes a few minutes):
   ```bash
   uv pip install -r install/requirements.txt --override install/overrides.txt
   ```

9. **Launch Jupyter** — it opens in your browser:
   ```bash
   jupyter notebook
   ```

10. **Open the notebook** `NucleoSeg3D_v1.6.41.ipynb` (or `NucleoSeg3D_LD_v1.2.2.ipynb` for LIVE/DEAD images).

**Next time**, open Terminal in the project folder and repeat only step 6 (activate) and step 9 (launch Jupyter).

#### Apple Silicon (M1/M2/M3): if step 8 fails

If step 8 fails with build errors for `tetgen` or `meshlib`, install [Miniforge](https://github.com/conda-forge/miniforge) and use a conda environment instead of steps 5–6:

- **Create the environment:**

  ```bash
  conda create -n nucleoseg3d python=3.10
  ```

- **Activate it** (this replaces step 6, also next time):

  ```bash
  conda activate nucleoseg3d
  ```

- Then continue from step 7.

---

### Linux

Open a terminal.

1. **Check that Python is installed** — it should print `Python 3.1x.x`:
   ```bash
   python3 --version
   ```

2. **Go to the folder where you want the project** (e.g. your home folder):
   ```bash
   cd ~
   ```

3. **Download the repository:**
   ```bash
   git clone https://github.com/edoborgiani/NucleoSeg3D.git
   ```

4. **Enter the project folder:**
   ```bash
   cd NucleoSeg3D
   ```

5. **Create a virtual environment** (an isolated Python for this project):
   ```bash
   python3 -m venv .venv
   ```
   On Debian/Ubuntu, if this fails with `ensurepip is not available`, run the command below (use e.g. `python3.11-venv` for a non-default version), then repeat step 5:
   ```bash
   sudo apt-get install python3-venv
   ```

6. **Activate it** — `(.venv)` appears at the start of the prompt:
   ```bash
   source .venv/bin/activate
   ```

7. **Install `uv`:**
   ```bash
   pip install uv
   ```

8. **Install the dependencies** (takes a few minutes):
   ```bash
   uv pip install -r install/requirements.txt --override install/overrides.txt
   ```

9. **Launch Jupyter** — it opens in your browser:
   ```bash
   jupyter notebook
   ```

10. **Open the notebook** `NucleoSeg3D_v1.6.41.ipynb` (or `NucleoSeg3D_LD_v1.2.2.ipynb` for LIVE/DEAD images).

**Next time**, open a terminal in the project folder and repeat only step 6 (activate) and step 9 (launch Jupyter).

#### Headless servers only

On a server without a display (e.g. an HPC cluster over SSH), napari needs a virtual display. Not needed on a desktop Linux installation. Before step 9:

- **Install the virtual display:**

  ```bash
  sudo apt-get install libxcb-xinerama0 xvfb
  ```

- **Point napari to it:**

  ```bash
  export DISPLAY=:99
  ```

- **Start it in the background:**

  ```bash
  Xvfb :99 -screen 0 1024x768x24 &
  ```

## Usage

Run the notebook cells in order. Each code cell has a one-line description above it (**Cell N** — title) and each setting a short comment on its line. Only Cells 3 and 4 need editing for a new dataset.

| Cells | Section | What happens |
| --- | --- | --- |
| 1–2 | Imports | Load the libraries and (re)load the helpers |
| 3–6 | Inputs and setup | Settings (input file or folder, ROI, diameters, method), exports and `custom_settings`, load the image, stain table; in batch mode Cell 6 runs the whole batch |
| 7–8 | Preparation | Channel preview, marker contrast, histogram rules, NUCLEI contrast, nucleus size measured in the image |
| 9–14 | Processing (optional) | Normalization, resampling, denoising + haze removal, contrast, smoothing, equalization |
| 15–22 | Segmentation | Threshold, nuclei, cytoplasm / PCM, marker labels, aggregates, napari viewers |
| 23–29 | Quantification | Per-cell tables, population summary, KDE / PDF report, distribution plots |
| 30–34 | Export | VTK / STL meshes, Excel, FEA mesh (`export_vtk`, `export_stl`, `export_fea` in Cell 4) |

- **Changing a setting:** the segmentation settings live in `settings/optimal_settings_v<version>.json`. To change one, name it in `custom_settings` (Cell 4), e.g. `{"nuclei_edge_fraction": 0.3}`, and re-run from Cell 4; an unknown name raises an error listing the valid ones.
- **Customizing the code:** all processing logic lives in `helpers/notebook_helpers.py` — customize functions there rather than in the notebook.
- **Checking the faster per-cell steps:** run `python helpers/check_speedups.py` (or `%run` it in a notebook cell) before committing helper changes. It compares the helpers of git `HEAD` with the current ones on a synthetic image and prints SAME or DIFFERENT for every step.

### 2D images
2D images are detected automatically (Cell 5 prints whether the image is 2D or 3D).
- The plane is given a 1 µm thickness, so every "volume" is an area in µm².
- Plain TIFFs without OME metadata are read by their dimensions: 2 = one 2D channel, 3 = a 2D image with channels, 4 = a 3D stack with channels.
- The nucleus can't be measured in a single plane, so set `nuclei_diameter` (Cell 3) to the real nucleus size.
- The VTK, STL, single-cell VTK and FEA exports are skipped.

## Validation

The segmentation settings were tuned against manually annotated 3D images (the ground truths). The scores and the tuning records are stored with the settings, in `settings/optimal_settings_v<version>.json`. The tuning scripts and ground-truth images are not part of this repository.

**Score.** Nuclei are matched to the annotation by overlap (IoU). F1@0.5 counts a nucleus as found when it overlaps its annotation by IoU ≥ 0.5; mean F1 averages the F1 over IoU 0.5–0.75, so it also rewards accurate outlines.

Six ground truths, each scored **as a new image**: calibrated NUCLEI contrast, nucleus size measured in the image and edge fraction from its own NUCLEI histogram.

| Image | Mean F1 | F1@0.5 | Mean F1, previous tuning round |
| --- | --- | --- | --- |
| GT1 | 0.300 | 0.655 | 0.304 |
| GT2 | 0.605 | 0.805 | 0.580 |
| GT3 | 0.565 | 0.771 | 0.391 |
| GT4 | 0.649 | 0.829 | 0.418 |
| GT5 | 0.608 | 0.706 | 0.440 |
| GT6 | 0.629 | 0.829 | 0.465 |
| **All** | **0.559** | **0.766** | **0.433** |

The last column is the previous internal tuning round (no histogram rule, one shared edge fraction) on the same six images, scored the same way.

- **Histogram rule** (nuclei edge fraction from the NUCLEI signal-to-noise ratio): checked leave-one-image-out, i.e. fitted on five images and scored on the sixth. Mean F1 0.552 with the rule, against 0.540 for the best single shared edge fraction.
- **Cell bodies**: scored against Cellpose (cyto3) cell bodies of the annotated nuclei, as mean cell IoU: 0.556 over the six images (0.477–0.652 per image). These measure agreement with Cellpose rather than accuracy.
- **LIVE/DEAD**: uses the same settings, validated on nuclei, not on LIVE/DEAD images. Its call and bright-signal filter have not been validated against annotations.

## Requirements
See `install/requirements.txt` for the full list. Key dependencies:
- `napari[all]`, `numpy`, `scipy`, `scikit-image`, `matplotlib`, `pandas`
- `jupyter` (includes `ipywidgets`, used by the interactive stain table), with `ipykernel<7`: with ipykernel 7 napari windows don't open (Windows) or freeze (macOS). On an existing environment, run `uv pip install "ipykernel<7"` and restart the kernel.
- `aicsimageio[nd2]`, `nd2reader`, `aicspylibczi` + `fsspec`, `readlif`, `oiffile` — image readers (ND2, TIFF/OME-TIFF, CZI, LIF, OIB); plain TIFFs are read with `tifffile`, installed with aicsimageio
- `tensorflow`, `csbdeep`, `stardist`, `cellpose` — segmentation models
- `pyvista`, `SimpleITK`
- `meshio`, `tetgen`, `meshlib`
- `xlsxwriter`, `reportlab`, `Pillow`

## Contributing
Contributions are welcome. Please open issues or pull requests for bug fixes, improvements, or new features.

## License
This project is licensed under the MIT License.

## Acknowledgments
- Napari team and contributors
- scikit-image, numpy, scipy, and matplotlib communities

---
For questions or support, please open an [issue on GitHub](https://github.com/edoborgiani/NucleoSeg3D/issues).
