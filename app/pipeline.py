"""The NucleoSeg3D single-file pipelines without Jupyter.

Two analyses, as in the two notebooks:

- ``mode="nuclei"``: nuclei segmentation (``NucleoSeg3D_v1.6.43.ipynb``,
  Cells 5-34): nuclei, cell bodies, PCM, marker-positive cells, aggregates;
- ``mode="ld"``: LIVE/DEAD (``NucleoSeg3D_LD_v1.2.3.ipynb``, Cells 5-33):
  nuclei from the nuclear markers, cell bodies from the cytoplasmic markers,
  and a LIVE / DEAD / UNCLASSIFIED call for every cell.

`run_pipeline` is a generator: it runs the same helper calls as the
notebook, in the same order and with the same validated settings (the
settings version chosen in the panel, by default the best-scoring one), and
*yields* events the GUI shows while the processing goes on:

- `Step`: a new step starts (for the progress bar and the status line);
- `Layer`: an image or labels layer to add to napari (each processing stage,
  the threshold islands, the segmentation results);
- `Finished`: the run is over (where the outputs are, how many cells).

It runs in a worker thread (napari ``create_worker``); the GUI adds the
layers on the main thread. Nothing here touches Qt or napari.

Differences from the notebooks (prototype):

- the contrast is calibrated from each channel's histogram (or reused from
  the setup file); with ``manual_contrast`` the run pauses (`ContrastRequest`)
  and the contrast / gamma of every channel is set by hand in the app's own
  napari window, starting from those values. The hand-set values are kept for
  every channel, NUCLEI included (the notebooks replace the NUCLEI contrast
  with the calibrated one);
- the ROI is typed in the panel or drawn on the preview in the app's own
  napari window (not in a separate blocking window);
- the inline plots are not drawn; they are saved as PNG next to the results;
- the single-cell VTK export is not available.
"""

from __future__ import annotations

import gc
import json
import os
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime

import numpy as np

MODES = ("nuclei", "ld")


# --------------------------------------------------------------------------
# Events sent to the GUI
# --------------------------------------------------------------------------

@dataclass
class Step:
    index: int          # 1-based
    total: int
    title: str


@dataclass
class Layer:
    kind: str           # "image" or "labels"
    name: str
    data: object
    scale: tuple
    group: str          # layers of one group are shown / hidden together
    colormap: str | None = None
    visible: bool = True
    translate: tuple | None = None       # world offset (um): the ROI corner in the full image
    opacity: float = 1.0
    contrast_limits: tuple | None = None


@dataclass
class Result:
    """Results for the Results window, sent as soon as they are known.
    ``values`` (``{name: value}``) are added to the section ``section``;
    ``table`` (a DataFrame) replaces it."""
    section: str
    values: dict | None = None
    table: object = None


@dataclass
class ContrastRequest:
    """The run waits for the contrast / gamma of every channel (hand-set
    contrast). ``channels``: one dict per channel, in the order of the stain
    table: ``condition``, ``marker``, ``colormap``, ``data`` (Z, Y, X, uint8,
    the 0-255 scale the contrast refers to), ``cont_min``, ``cont_max``,
    ``gamma`` (the starting values: saved or calibrated). The GUI answers
    with `answer` (``{condition: (cont_min, cont_max, gamma)}``) or `cancel`;
    the pipeline thread waits in `wait`."""
    channels: list
    scale: tuple
    translate: tuple | None
    note: str = ""
    _event: threading.Event = field(default_factory=threading.Event, repr=False)
    _values: dict | None = field(default=None, repr=False)

    def answer(self, values):
        self._values = dict(values)
        self._event.set()

    def cancel(self):
        self._values = None
        self._event.set()

    def wait(self):
        self._event.wait()
        return self._values


@dataclass
class Finished:
    output_dir: str
    n_cells: int
    seconds: float
    summary: str = ""


# --------------------------------------------------------------------------
# Settings of one run (what the notebooks ask in Cells 3-5)
# --------------------------------------------------------------------------

@dataclass
class RunSettings:
    input_file: str                        # an image, or a LIVE/DEAD pair file (.ldpair)
    output_dir: str
    stain_rows: list                       # the stain table of the mode
    mode: str = "nuclei"                   # "nuclei" or "ld"
    # validated settings file ("best" or e.g. "1.6.43"; LIVE/DEAD: the LD version, e.g. "1.2.3")
    settings_version: str = "best"
    settings_path: str | None = None       # the settings file itself (overrides settings_version)
    roi: tuple = (0, 0, 0, 0, 0, 0)        # [x0, x1, y0, y1, z0, z1]; 0 = full range
    voxel_size: tuple = (None, None, None)  # (X, Y, Z) um, used only where the file has none
    name_setup: str = "experiment"
    use_setup: bool = True
    manual_contrast: bool = False          # set the contrast / gamma by hand (ContrastRequest)
    nuclei_diameter: float = 8.0
    cell_diameter: float = 20.0
    trig_cellpose: bool = False
    trig_stardist: bool = False
    trig_cellpose_cyto: bool = False
    multilabel: bool = True
    # nuclei mode
    aggregate_distance_factor: float = 0.05
    pcm_thickness_factor: float = 0.05
    # LIVE/DEAD mode. The bright-signal filter: from the LIVE/DEAD settings file
    # (LD v1.2.3 on) unless ld_filter_by_hand; LD v1.2.2 always uses these values.
    ld_filter_by_hand: bool = False
    ld_min_brightness: float = 0.3
    ld_edge_brightness: float = 0.15
    ld_min_snr: float = 5.0
    min_positive_fraction: float = 0.2
    ld_rule: str = "dead_priority"
    live_file: str | None = None           # separate LIVE / DEAD images (for the report)
    dead_file: str | None = None
    # processing steps to skip (keys of PROCESSING_STEPS); none = validated settings
    skip_steps: tuple = ()
    # exports
    export_vtk: bool = False
    export_stl: bool = False
    export_fea: bool = False
    custom_settings: dict = field(default_factory=dict)


# The optional processing steps (notebook Cells 9-14): key -> label. Each can
# be skipped; a skipped step passes its input on unchanged.
PROCESSING_STEPS = {
    "normalize": "Normalize (Cell 9)",
    "resample": "Resample to isotropic voxels (Cell 10)",
    "denoise": "Denoise and remove haze (Cell 11)",
    "contrast": "Contrast and gamma (Cell 12)",
    "smooth": "Smooth (Cell 13)",
    "equalize": "Equalize (Cell 14)",
}

STEPS_NUCLEI = (
    "Load the image",
    "Contrast and settings adapted to the image",
    "Normalize",
    "Resample to isotropic voxels",
    "Denoise and remove haze",
    "Contrast and gamma",
    "Smooth",
    "Equalize",
    "Threshold",
    "Segment nuclei",
    "Segment cell bodies",
    "Pericellular matrix",
    "Marker-positive cells",
    "Aggregates",
    "Quantify",
    "Reports (Excel, PDF)",
    "3D exports",
)

STEPS_LD = (
    "Load the image",
    "Contrast and settings adapted to the image",
    "Normalize",
    "Resample to isotropic voxels",
    "Denoise and remove haze",
    "Contrast and gamma",
    "Smooth",
    "Equalize",
    "Threshold (bright LIVE/DEAD signal only)",
    "Segment nuclei (nuclear markers)",
    "Segment cell bodies (cytoplasmic markers)",
    "LIVE/DEAD call",
    "Quantify",
    "Reports (Excel, PDF, plots)",
    "3D exports",
)

STEPS = STEPS_NUCLEI  # (kept for older code)


def steps_for(mode):
    return STEPS_LD if mode == "ld" else STEPS_NUCLEI


def stain_table_file(name_setup, mode):
    """The saved stain table of an experiment (as the notebooks name it)."""
    return f"{name_setup}_ld_stain_dict.json" if mode == "ld" else f"{name_setup}_stain_dict.json"


# --------------------------------------------------------------------------
# Validated settings files
# --------------------------------------------------------------------------

def user_settings_dir():
    """Folder for settings files added without updating the app:
    ``NUCLEOSEG3D_SETTINGS_DIR`` if set, else ``<home>/NucleoSeg3D/settings``."""
    from pathlib import Path

    folder = os.environ.get("NUCLEOSEG3D_SETTINGS_DIR")
    return Path(folder) if folder else Path.home() / "NucleoSeg3D" / "settings"


def _version_key(version):
    import re
    return [int(p) for p in re.findall(r"\d+", str(version))] or [0]


def _settings_records(prefix, required=("settings",)):
    """``{version: (path, source, record)}`` of the settings files
    ``<prefix><version>.json`` of the app (``settings/``) and of
    `user_settings_dir` (a file there replaces a bundled file of the same
    version). Broken files are skipped with a message."""
    from helpers import optimal_settings as osx

    found = {}
    for source, folder in (("app", osx.SETTINGS_DIR), ("added", user_settings_dir())):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob(f"{prefix}*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(record.get("settings"), dict):
                    raise ValueError("no 'settings' block")
                missing = [k for k in required if k not in record]
                if missing:
                    raise ValueError(f"no {', '.join(missing)}")
            except Exception as error:  # noqa: BLE001 - skip a broken file, say why
                print(f"Settings file skipped ({path}): {error}")
                continue
            version = str(record.get("version") or path.stem.removeprefix(prefix))
            found[version] = (str(path), source, record)
    return found


def settings_versions(mode="nuclei"):
    """The validated settings of an analysis, best first.

    Nuclei segmentation: the settings files ``optimal_settings_v<version>.json``
    of the app and of `user_settings_dir`. ``best`` = the best nuclei scores on
    the manual ground truths, compared on the ground truths both files were
    scored on (as ``helpers.optimal_settings.best_version``). Each dict has
    ``version``, ``path``, ``source`` ('app' or 'added'), ``mean_f1``,
    ``f1_50``, ``n_ground_truths``, ``best`` and ``options`` (the opt-in
    settings the file knows, e.g. ``nuclei_depth_window``).

    LIVE/DEAD: the LIVE/DEAD settings files ``optimal_settings_ld_v<version>.json``
    (LD v1.2.3 on: validated on a LIVE/DEAD ground truth, with the
    bright-signal filter), plus LD v1.2.2 (the best nuclei settings with the
    LIVE/DEAD changes, the bright-signal filter set in the panel). ``best`` =
    the newest LIVE/DEAD settings file. Each dict has ``version``, ``path``,
    ``source``, ``best``, ``summary``, ``nuclei_version`` and ``ld_filter``
    (True when the file sets the bright-signal filter)."""
    if mode == "ld":
        found = _settings_records("optimal_settings_ld_v", ("nuclei_settings_version",))
        out = [dict(version="1.2.2", path=None, source="app", best=False, ld_filter=False,
                    nuclei_version="best",
                    summary="the best nuclei settings with the LIVE/DEAD changes (no "
                            "LIVE/DEAD ground truth); bright-signal filter set in the panel")]
        for version, (path, source, record) in found.items():
            out.append(dict(version=version, path=path, source=source, best=False,
                            ld_filter=True,
                            nuclei_version=str(record["nuclei_settings_version"]),
                            summary=str((record.get("validation") or {}).get("summary") or "")))
        newest = max((d for d in out if d["path"]), key=lambda d: _version_key(d["version"]),
                     default=out[0])
        newest["best"] = True
        out.sort(key=lambda d: (not d["best"], [-p for p in _version_key(d["version"])]))
        return out

    from helpers import optimal_settings as osx

    found = _settings_records("optimal_settings_v")
    out, records = [], []
    for version, (path, source, record) in found.items():
        v = (record.get("validation") or {}).get("all") or {}
        out.append(dict(version=version, path=path, source=source,
                        mean_f1=float(v.get("mean_f1") or 0.0),
                        f1_50=float(v.get("f1_50") or 0.0),
                        n_ground_truths=len(record.get("ground_truths") or []),
                        best=False,
                        options=sorted(k for k in OPT_IN_SETTINGS if k in record["settings"])))
        records.append(record)
    if out:
        out[osx.best_record_index(records)]["best"] = True
    out.sort(key=lambda d: (not d["best"], [-p for p in _version_key(d["version"])]))
    return out


# Opt-in settings (v1.6.42 nuclei, v1.6.43 cell bodies; off by default, not
# validated leave-one-image-out): name -> value that switches it on. The
# second pass, the truncation rule and the membrane border work with every
# settings version (`load_optimal_settings` adds them); the per-depth window
# needs a settings file that has it.
OPT_IN_SETTINGS = {
    "nuclei_depth_window": True,
    "nuclei_drop_truncated": True,
    "nuclei_second_pass_gamma": 1.0,
    "cyto_membrane_weight": 0.5,
}
OPT_IN_EVERY_VERSION = ("nuclei_drop_truncated", "nuclei_second_pass_gamma",
                        "cyto_membrane_weight")
OPT_IN_LABELS = {
    "nuclei_depth_window": "Per-depth NUCLEI contrast (deep stacks)",
    "nuclei_drop_truncated": "Drop nuclei cut by the image border",
    "nuclei_second_pass_gamma": "Second pass for dim nuclei",
    "cyto_membrane_weight": "Membrane stain as the border between cells",
}


# --------------------------------------------------------------------------
# Input file
# --------------------------------------------------------------------------

@contextmanager
def voxel_size_fallback(voxel_size_xyz):
    """Voxel sizes missing from the file are taken from the panel instead of
    being asked with ``input()`` (which a windowed app cannot answer)."""
    from helpers import notebook_helpers as nh

    original = nh._prompt_missing_voxel_sizes

    def fill(r_X, r_Y, r_Z):
        read = (r_X, r_Y, r_Z)
        values = [v if v is not None else typed for v, typed in zip(read, voxel_size_xyz)]
        missing = [axis for axis, v in zip("XYZ", values) if not v]
        if missing:
            raise ValueError(f"The file has no voxel size for {', '.join(missing)}: "
                             "type it in the panel (Voxel size).")
        print(f"Voxel size {', '.join(a for a, v in zip('XYZ', read) if v is None)} "
              "taken from the panel.")
        return (*values, True)

    nh._prompt_missing_voxel_sizes = fill
    try:
        yield
    finally:
        nh._prompt_missing_voxel_sizes = original


def resolve_input(input_file, dead_file=None):
    """The file the pipeline reads: *input_file*, or (LIVE/DEAD with a
    separate DEAD image) a pair file ``<name>.ldpair`` written next to the
    LIVE image, read as one image (channels 'LIVE - ...' then 'DEAD - ...')."""
    if not dead_file:
        return input_file
    from helpers import notebook_helpers as nh
    return str(nh.combine_live_dead_inputs(None, input_file, dead_file))


def read_file_info(input_file, dead_file=None):
    """Channels, voxel size and shape of a file, without reading its pixels.

    Returns a dict: ``input_file`` (the file to run on; a pair file for
    separate LIVE / DEAD images), ``channels`` (names, as the stain table
    needs them), ``voxel_size`` (X, Y, Z in um; None where the file has none),
    ``shape`` (Z, Y, X, C) and ``is_2d``.
    """
    from helpers import notebook_helpers as nh

    input_file = resolve_input(input_file, dead_file)
    meta = nh.open_image_file(input_file)
    file_meta = nh.read_file_metadata(input_file, meta)
    channels = [str(c) for c in (file_meta.get("channels") or [])]
    shape = tuple(int(v) for v in meta.shape)          # (T, C, Z, Y, X)
    n_c, n_z, n_y, n_x = shape[-4:]
    sizes = meta.physical_pixel_sizes
    voxel = tuple(float(v) if v else None for v in (sizes.X, sizes.Y, sizes.Z))
    return {"input_file": input_file, "channels": channels, "voxel_size": voxel,
            "shape": (n_z, n_y, n_x, n_c), "is_2d": n_z == 1, "date": file_meta.get("date")}


def load_preview(input_file):
    """The whole image (Z, Y, X, C) for drawing the ROI: read lazily (dask)
    when the file is large, as the notebooks' interactive ROI does."""
    from helpers import notebook_helpers as nh

    meta = nh.open_image_file(input_file)
    data = None
    if nh._estimate_full_image_bytes(meta) > nh._LAZY_LOAD_THRESHOLD_BYTES:
        data = nh._lazy_image_data(meta)
    if data is None:
        data = meta.get_image_data("ZYXC", T=0)
    return data


# --------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------

def _channel_layers(image_zyxc, stain_table, prefix, scale, group, translate, visible=True):
    """One image layer per channel, named and coloured as in the notebook viewers."""
    from helpers.notebook_helpers import _napari_colormap

    for c in range(image_zyxc.shape[3]):
        condition = stain_table.index[c]
        marker = stain_table["Marker"].iloc[c]
        yield Layer("image", f"{prefix} {condition} ({marker})", image_zyxc[..., c], scale,
                    group=group, colormap=_napari_colormap(stain_table["Color"].iloc[c]),
                    visible=visible, translate=translate)


def _threshold_layers(im, stain_complete_df, scale, translate):
    from scipy import ndimage as ndi

    for c in range(im['Threshold image'].shape[3]):
        condition = stain_complete_df.index[c]
        marker = stain_complete_df["Marker"].iloc[c]
        islands, _ = ndi.label(im['Threshold image'][..., c] > 0)
        yield Layer("labels", f"Thresh islands {condition} ({marker})", islands.astype(np.int32),
                    scale, group="THRESHOLD", translate=translate)


def _labels(data):
    data = np.asarray(data)
    return data if np.issubdtype(data.dtype, np.integer) else data.astype(np.int32)


def _n_labels(labels):
    """Number of objects in a label image."""
    labels = np.asarray(labels)
    return int(np.unique(labels[labels > 0]).size) if labels.size else 0


def _percent(n, total):
    return f"{n}  ({100.0 * n / total:.1f} %)" if total else str(n)


def _mean_sd(values):
    """``(mean, sd)`` of a per-cell value list (NaN if there is none)."""
    try:
        arr = np.asarray(values, dtype=float).ravel()
        arr = arr[~np.isnan(arr)]
    except (TypeError, ValueError):
        return np.nan, np.nan
    return (float(arr.mean()), float(arr.std())) if arr.size else (np.nan, np.nan)


def _settings_result(s, opt, nuclei_diameter, mode_label):
    values = {
        "Analysis": mode_label,
        "Settings": f"v{opt.get('_version')}",
        "Nucleus diameter (measured)": f"{nuclei_diameter:.2f} µm",
        "Resolution (scale factor)": f"{opt.get('scale_factor', float('nan')):.3g}",
        "Contrast": "set by hand" if s.manual_contrast else "calibrated / saved",
        "Skipped steps": ", ".join(PROCESSING_STEPS[k] for k in s.skip_steps) or "none",
        "Depth correction": "on" if opt.get("z_atten_correction") else "off",
    }
    if "ld_settings_version" in opt:
        values["Settings"] = (f"LD v{opt['ld_settings_version']} "
                              f"(nuclei settings v{opt.get('_version')})")
    for name, old, new, src in opt.get("_histogram_changes") or []:
        values[f"{name} (from the histogram)"] = f"{old} → {new}"
    on = [OPT_IN_LABELS[k] for k in OPT_IN_SETTINGS if k in s.custom_settings]
    if on:
        values["Opt-in (not validated)"] = ", ".join(on)
    if opt.get("_depth_window_note"):
        values["Per-depth NUCLEI window"] = opt["_depth_window_note"]
    snr = ((opt.get("_histogram_features") or {}).get("NUCLEI") or {}).get("snr")
    if snr is not None and np.isfinite(snr) and snr < 20.0:
        values["Warning"] = (f"high background in the NUCLEI channel (signal-to-noise "
                             f"{snr:.1f}): dim nuclei may be missed"
                             + ("" if opt.get("nuclei_second_pass_gamma") else
                                "; try 'Second pass for dim nuclei'"))
    return Result("Settings used", values)


def _nuclei_population(labels_df, stain_df):
    """Nuclei mode: the summary of `print_population_summary` as results:
    an overview (cells, nuclei, sizes) and one row per marker / combination."""
    import pandas as pd
    from helpers import notebook_helpers as nh

    labels_df, is_2d = nh._volume_column_names(labels_df)
    unit = "µm²" if is_2d else "µm³"
    nuclei_rows = labels_df[labels_df["Condition"] == "NUCLEI"]
    cyto_rows = labels_df[labels_df["Condition"] == "CYTOPLASM"]
    total_nuclei = int(nuclei_rows.iloc[0]["Number"]) if not nuclei_rows.empty \
        else int(labels_df.iloc[0]["Number"]) if len(labels_df) else 0
    total_cells = total_nuclei
    if not cyto_rows.empty and int(cyto_rows.iloc[0]["Number"]) > 0:
        total_cells = int(cyto_rows.iloc[0]["Number"])

    overview = {"Cells": total_cells, "Nuclei": total_nuclei}
    word = "area" if is_2d else "volume"
    if not nuclei_rows.empty:
        m, sd = _mean_sd(nuclei_rows.iloc[0]["Nuclei size [um3]"])
        overview[f"Nucleus {word}"] = f"{m:.1f} ± {sd:.1f} {unit}"
    if "CYTOPLASM" in stain_df.index and not cyto_rows.empty:
        m, sd = _mean_sd(cyto_rows.iloc[0]["Cytoplasm size [um3]"])
        overview[f"Cell {word}"] = f"{m:.1f} ± {sd:.1f} {unit}"

    rows = []
    for combination, row in labels_df.iterrows():
        if row["Condition"] in ("NUCLEI", "CYTOPLASM", "NUCLEI + CYTOPLASM"):
            continue
        n = int(row["Number"])
        out = {"Marker": combination, "Condition": row["Condition"], "Positive cells": n,
               "% of cells": round(100.0 * n / total_cells, 1) if total_cells else np.nan,
               "Mean intensity (positive)": round(_mean_sd(row["Avg. marker intensity"])[0], 2)}
        if "Avg. marker intensity (all cells)" in labels_df.columns:
            out["Mean intensity (all cells)"] = round(
                _mean_sd(row["Avg. marker intensity (all cells)"])[0], 2)
        rows.append(out)
    table = pd.DataFrame(rows).set_index("Marker") if rows else None
    return overview, table


def _output_files_result(output_dir):
    import pandas as pd

    rows = []
    for name in sorted(os.listdir(output_dir)):
        path = os.path.join(output_dir, name)
        if os.path.isfile(path):
            rows.append({"File": name, "Size": f"{os.path.getsize(path) / 1e6:.2f} MB"})
    return Result("Output files", table=pd.DataFrame(rows).set_index("File") if rows else None,
                  values=None if rows else {"(none)": ""})


def _final_results(started, output_dir):
    import time

    minutes, seconds = divmod(int(time.time() - started), 60)
    yield Result("Overview", {"Run time": f"{minutes} min {seconds} s",
                              "Output folder": output_dir})
    try:
        yield _output_files_result(output_dir)
    except OSError as error:
        print(f"Output files not listed: {error}")


def _save_figure(result, input_file, output_dir, suffix):
    """Save a figure returned by a plotting helper as ``<file><suffix>``."""
    import matplotlib.pyplot as plt
    from helpers import notebook_helpers as nh

    fig = result[0] if isinstance(result, tuple) else result
    if fig is None:
        return
    path = nh._stem_output_path(input_file, suffix, output_dir)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def run_pipeline(s: RunSettings):
    """Run the whole single-file pipeline of ``s.mode``; yields `Step`,
    `Layer` and `Finished`."""
    import matplotlib.pyplot as plt

    if s.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {s.mode!r}")
    output_dir = os.path.abspath(s.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    # The setup files (<name_setup>_setup.csv) are written to the working
    # folder, as in the notebooks: here that is the output folder.
    previous_cwd = os.getcwd()
    os.chdir(output_dir)
    try:
        run = _run_ld if s.mode == "ld" else _run_nuclei
        yield from run(s, os.path.abspath(s.input_file), output_dir)
    finally:
        os.chdir(previous_cwd)
        plt.close("all")
        gc.collect()


class _Steps:
    """Numbered steps: prints the title and returns the `Step` event."""

    def __init__(self, titles):
        self.titles = titles
        self.n = 0

    def __call__(self):
        import matplotlib.pyplot as plt

        self.n += 1
        plt.close("all")  # the helpers draw a histogram per step; nothing shows them here
        total = len(self.titles)
        print(f"\n=== {self.n}/{total}. {self.titles[self.n - 1]} ===")
        return Step(self.n, total, self.titles[self.n - 1])


def _load(s, input_file, opt, stain_dict):
    """Cells 5-7 of both notebooks: image (ROI), stain table. Returns what
    the next cells need, and the scale / offset of the layers."""
    from helpers import notebook_helpers as nh

    with voxel_size_fallback(s.voxel_size):
        (meta, img, r_X, r_Y, r_Z, file_meta, ROI_print,
         cyto_factor, _, zooms, used_lazy_loading) = nh.initialize_dataset(
            input_file, list(s.roi),
            nuclei_diameter=s.nuclei_diameter,
            cell_diameter=s.cell_diameter,
            scale_factor=opt["scale_factor"],
            zoom_factors=opt["zoom_factors"],
        )
    is_2d = img.shape[0] == 1
    print("2D image: segmentation in 2D, sizes as areas [um2], 3D exports skipped."
          if is_2d else f"3D image: {img.shape[0]} Z planes.")
    im, _, _, _, _, stain_df, _ = nh.prepare_and_preview(
        img, s.nuclei_diameter, s.cell_diameter, stain_dict, file_meta,
        napari_module=None, r_xyz=(r_X, r_Y, r_Z), show_viewer=False)
    del img
    x0, _, y0, _, z0, _ = (int(v) for v in s.roi)
    # The layers are placed where the ROI is in the full image (so they line
    # up with the ROI preview).
    translate = (0.0 if is_2d else z0 * r_Z, y0 * r_Y, x0 * r_X)
    return dict(meta=meta, r_X=r_X, r_Y=r_Y, r_Z=r_Z, file_meta=file_meta, ROI_print=ROI_print,
                cyto_factor=cyto_factor, zooms=zooms, used_lazy_loading=used_lazy_loading,
                is_2d=is_2d, im=im, stain_df=stain_df, translate=translate)


def _manual_contrast(s, im_original, stain_complete_df, original_stain_complete_df, scale,
                     translate, nuclear_label):
    """Hand-set contrast (``s.manual_contrast``): yield a `ContrastRequest`
    with every channel at its current (saved or calibrated) values, wait for
    the answer, write it into both stain tables and ``<name_setup>_setup.csv``.
    Returns False if the run was stopped at the window."""
    from helpers import notebook_helpers as nh
    from helpers.notebook_helpers import _napari_colormap

    channels = []
    for c, condition in enumerate(stain_complete_df.index):
        row = stain_complete_df.loc[condition]
        channels.append(dict(
            condition=condition, marker=row["Marker"], colormap=_napari_colormap(row["Color"]),
            data=nh._normalize_channel_to_uint8_view(im_original[..., c]),
            cont_min=int(row["Cont_min"]), cont_max=int(row["Cont_max"]),
            gamma=float(row["Gamma"])))
    request = ContrastRequest(
        channels=channels, scale=scale, translate=translate,
        note=(f"{nuclear_label} start at the contrast the segmentation was validated with "
              "(calibrated from their histogram); changing them departs from the validated "
              "settings."))
    print("Waiting for the contrast and gamma of each channel (napari window)…")
    yield request
    values = request.wait()
    del channels, request
    if values is None:
        print("Stopped at the contrast window.")
        return False

    for condition, (cont_min, cont_max, gamma) in values.items():
        cont_min = int(np.clip(round(cont_min), 0, 254))
        cont_max = int(np.clip(round(cont_max), cont_min + 1, 255))
        for df in (stain_complete_df, original_stain_complete_df):
            df.loc[condition, "Cont_min"] = cont_min
            df.loc[condition, "Cont_max"] = cont_max
            df.loc[condition, "Gamma"] = round(float(gamma), 3)
    print("Contrast and gamma set by hand:")
    print(stain_complete_df[["Marker", "Cont_min", "Cont_max", "Gamma"]].to_string())
    _save_setup_csv(s.name_setup, stain_complete_df)
    return True


def _save_setup_csv(name_setup, stain_complete_df):
    """Save the contrast / gamma in ``<name_setup>_setup.csv`` (the notebooks'
    setup file, reused by the next image of the experiment): the rows of these
    channels are replaced, the other saved rows kept."""
    import pandas as pd

    keys = ["Condition", "Marker", "Laser"]
    columns = keys + ["Cont_min", "Cont_max", "Gamma"]
    current = stain_complete_df.reset_index()[columns].astype({k: str for k in keys})
    path = f"{name_setup}_setup.csv"
    if os.path.exists(path):
        try:
            saved = pd.read_csv(path, dtype={k: str for k in keys})[columns]
            current_keys = set(map(tuple, current[keys].to_numpy()))
            saved = saved[[tuple(k) not in current_keys for k in saved[keys].to_numpy()]]
            current = pd.concat([saved, current], ignore_index=True)
        except Exception as error:  # noqa: BLE001 - an unreadable file is replaced
            print(f"Could not read {path} ({error}): it is replaced.")
    current.sort_values(by="Condition").to_csv(path, index=False)
    print(f"Contrast setup saved: {os.path.abspath(path)}")


def _write_run_record(s, input_file, output_dir, opt, **extra):
    from helpers import notebook_helpers as nh

    settings_path = os.path.join(output_dir, nh._image_stem(input_file) + "_app_settings.json")
    record = asdict(s)
    record.update(date=datetime.now().isoformat(timespec="seconds"),
                  settings_version_used=opt.get("_version"), **extra)
    with open(settings_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=str)
    print(f"Run settings saved at: {settings_path}")


def _processing(s, im, stain_complete_df, opt, meta, zooms, step, correct_depth, remove_haze,
                scale_original, translate, depth_window=lambda r_z: None):
    """Cells 9-14 (both notebooks): normalize, resample, denoise + haze,
    contrast / gamma, smooth, equalize; a layer group per stage. The steps in
    ``s.skip_steps`` are skipped as in the notebooks (their input is passed
    on unchanged; `complete_skipped_steps` completes the stages).
    ``depth_window(r_z)``: the ``depth_window`` argument of
    `run_contrast_gamma` at the current Z voxel size (nuclei v1.6.42)."""
    from helpers import notebook_helpers as nh

    skip = set(s.skip_steps)
    scale = scale_original  # until the image is resampled

    def skipped(key):
        if key in skip:
            print(f"Skipped ({PROCESSING_STEPS[key]}): its input is passed on unchanged. "
                  "Skipping departs from the validated settings.")
            return True
        return False

    yield step()
    if not skipped("normalize"):
        import matplotlib.pyplot as plt
        before = set(plt.get_fignums())
        im = correct_depth(im)  # off unless z_atten_correction (depth correction tick box)
        new = sorted(set(plt.get_fignums()) - before)
        if new:  # the depth profile drawn by the correction
            try:
                _save_figure(plt.figure(new[-1]), s.input_file, None, "_depth_profile.png")
            except Exception as error:  # a plot must not stop the run
                print(f"Depth profile not saved: {error}")
        im = nh.run_normalize(im, stain_complete_df=stain_complete_df)
        yield from _channel_layers(im['Normalized image'], stain_complete_df, "NORMALIZED",
                                   scale, "NORMALIZED", translate)

    yield step()
    if not skipped("resample"):
        im, r_zX, r_zY, r_zZ = nh.run_resample(
            im, stain_complete_df=stain_complete_df, zoom_factors=zooms, meta=meta,
            edge_mode=opt["resample_edge_mode"])
        scale = (r_zZ, r_zY, r_zX)
        print(f"Voxel size after resampling: [{r_zX:.4g}, {r_zY:.4g}, {r_zZ:.4g}] um")
        yield from _channel_layers(im['Zoomed image'], stain_complete_df, "ZOOMED", scale,
                                   "ZOOMED", translate)

    yield step()
    if not skipped("denoise"):
        im = nh.run_denoise(im, stain_complete_df=stain_complete_df)
        im = remove_haze(im, scale)
        yield from _channel_layers(im['Denoised image'], stain_complete_df, "DENOISED", scale,
                                   "DENOISED", translate)

    yield step()
    if not skipped("contrast"):
        im = nh.run_contrast_gamma(im, stain_complete_df=stain_complete_df,
                                   depth_window=depth_window(scale[0]))
        yield from _channel_layers(im['Adjusted image'], stain_complete_df, "CORRECTED", scale,
                                   "CORRECTED", translate)

    yield step()
    if not skipped("smooth"):
        im = nh.run_smooth(im, stain_complete_df=stain_complete_df, sigma=opt["sigma"])
        yield from _channel_layers(im['Filtered image'], stain_complete_df, "FILTERED", scale,
                                   "FILTERED", translate)

    yield step()
    if not skipped("equalize"):
        im = nh.run_equalize(im, stain_complete_df=stain_complete_df,
                             num_plateaus=opt["num_plateaus"],
                             plateau_factor=opt["plateau_factor"])
        yield from _channel_layers(im['Equalized image'], stain_complete_df, "EQ", scale,
                                   "EQ", translate)
    return im


# --------------------------------------------------------------------------
# Nuclei segmentation (NucleoSeg3D v1.6.43)
# --------------------------------------------------------------------------

def _run_nuclei(s, input_file, output_dir):
    import time

    import matplotlib.pyplot as plt

    from helpers import notebook_helpers as nh
    from helpers import optimal_settings as osx
    from helpers.notebook_setup_helpers import resolve_stardist_flag

    started = time.time()
    step = _Steps(STEPS_NUCLEI)

    errors, _ = nh.validate_stain_rows(s.stain_rows, [r["channel"] for r in s.stain_rows])
    if errors:
        raise ValueError("Stain table: " + " ".join(errors))
    stain_dict, cyto_markers, membrane_markers = nh.stain_rows_result(s.stain_rows)
    with open(stain_table_file(s.name_setup, "nuclei"), "w", encoding="utf-8") as f:
        json.dump({"rows": s.stain_rows}, f, indent=2)
    print(f"stain_dict = {stain_dict}\ncyto_markers = {cyto_markers}\n"
          f"membrane_markers = {membrane_markers}")

    # ---- Cells 4-7: settings, image, stain table ---------------------------
    yield step()
    opt = osx.load_optimal_settings(s.custom_settings, version=s.settings_version,
                                    path=s.settings_path)
    trig_stardist = resolve_stardist_flag(s.trig_stardist)
    d = _load(s, input_file, opt, stain_dict)
    im, stain_df, translate, is_2d = d["im"], d["stain_df"], d["translate"], d["is_2d"]
    r_X, r_Y, r_Z = d["r_X"], d["r_Y"], d["r_Z"]
    scale_original = (r_Z, r_Y, r_X)
    yield from _channel_layers(im['Original image'], stain_df, "ORIGINAL", scale_original,
                               "ORIGINAL", translate)

    # ---- Cell 8: contrast, settings adapted to the image ------------------
    yield step()
    stain_df, stain_complete_df, original_stain_complete_df = nh.prepare_stain_settings(
        im['Original image'],
        stain_df=stain_df,
        name_setup=s.name_setup,
        use_setup=s.use_setup,
        calibrated_contrast=True,
        suggest_contrast=opt.get("suggest_contrast", False),
        r_xyz=(r_X, r_Y, r_Z),
    )
    osx.adapt_to_histograms(im['Original image'], stain_complete_df, opt)
    osx.set_nuclei_contrast(im['Original image'], stain_complete_df,
                            original_stain_complete_df, opt)
    osx.check_depth_window(im['Original image'], stain_complete_df, opt, r_Z)  # opt-in
    if s.manual_contrast:
        confirmed = yield from _manual_contrast(
            s, im['Original image'], stain_complete_df, original_stain_complete_df,
            scale_original, translate, "NUCLEI")
        if not confirmed:
            return
    print(stain_complete_df.to_string())
    nuclei_diameter, zooms, cyto_factor, adapt_changes = osx.adapt_to_image(
        im['Original image'], stain_complete_df, (r_Z, r_Y, r_X),
        s.nuclei_diameter, s.cell_diameter, opt, is_2d=is_2d)
    im = nh.reset_processing_steps(im)
    yield _settings_result(s, opt, nuclei_diameter, "Nuclei segmentation")

    # ---- Cells 9-14: processing --------------------------------------------
    im = yield from _processing(
        s, im, stain_complete_df, opt, d["meta"], zooms, step,
        correct_depth=lambda im: osx.correct_depth(im, stain_complete_df, opt, voxel_z=r_Z),
        remove_haze=lambda im, scale: osx.remove_haze(im, stain_complete_df, opt, scale),
        scale_original=scale_original, translate=translate,
        depth_window=lambda r_z: osx.depth_window_settings(opt, r_z))

    # ---- Cells 15-16: threshold, histograms ----------------------------------
    yield step()
    im, zooms, r_zX, r_zY, r_zZ, skipped_steps = nh.complete_skipped_steps(
        im, zoom_factors=zooms, r_xyz=(r_X, r_Y, r_Z))
    scale = (r_zZ, r_zY, r_zX)
    im = nh.run_threshold(
        im,
        stain_complete_df=stain_complete_df,
        nuclei_diameter=nuclei_diameter,
        cell_diameter=s.cell_diameter,
        r_zX=r_zX, r_zY=r_zY, r_zZ=r_zZ,
        threshold_method=opt["threshold_method"],
        global_threshold_weight=opt["global_threshold_weight"],
        sauvola_weight=opt["sauvola_weight"],
    )
    yield from _threshold_layers(im, stain_complete_df, scale, translate)
    nh.export_channel_histograms(
        im, stain_complete_df, input_file,
        ROI_print=d["ROI_print"], lazy_loading_used=d["used_lazy_loading"],
        name_setup=s.name_setup,
        nuclei_diameter=nuclei_diameter, cell_diameter=s.cell_diameter,
        cyto_factor=cyto_factor, pcm_thickness_factor=s.pcm_thickness_factor,
        zoom_factors=zooms, scale_factor=opt["scale_factor"],
        trig_cellpose=s.trig_cellpose, trig_stardist=trig_stardist,
        trig_cellpose_cyto=s.trig_cellpose_cyto,
        multilabel=s.multilabel, cyto_markers=cyto_markers,
        membrane_markers=membrane_markers,
        sigma=opt["sigma"], num_plateaus=opt["num_plateaus"],
        plateau_factor=opt["plateau_factor"], threshold_method=opt["threshold_method"],
        nuclei_split_config=opt["nuclei_split_config"],
        aggregate_distance_factor=s.aggregate_distance_factor,
        output_dir=output_dir,
        extra_params={'Skipped processing steps': '; '.join(skipped_steps) or 'none',
                      'Run from': 'NucleoSeg3D desktop app',
                      **osx.settings_for_report(opt, adapt_changes)},
    )
    r_zxyz = (r_zX, r_zY, r_zZ)

    # ---- Cells 17-21: segmentation -------------------------------------------
    yield step()
    seg = nh.segment_nuclei(
        im,
        stain_df=stain_df,
        stain_complete_df=stain_complete_df,
        r_zxyz=r_zxyz,
        nuclei_diameter=nuclei_diameter,
        trig_stardist=trig_stardist,
        trig_cellpose=s.trig_cellpose,
        **osx.segmentation_settings(opt),
    )
    if 'Nuclei' in seg:
        yield Layer("labels", "Nuclei", _labels(seg['Nuclei']), scale, group="NUCLEI",
                    translate=translate)
    n_nuclei = _n_labels(seg['Nuclei']) if 'Nuclei' in seg else 0
    yield Result("Overview", {"Nuclei": n_nuclei})

    yield step()
    seg, stain_complete_df = nh.segment_cytoplasm(
        im,
        im_segmentation_stack=seg,
        stain_df=stain_df,
        stain_complete_df=stain_complete_df,
        cyto_markers=cyto_markers,
        membrane_markers=membrane_markers,
        cyto_factor=cyto_factor,
        nuclei_diameter=nuclei_diameter,
        cell_diameter=s.cell_diameter,
        trig_cellpose_cyto=s.trig_cellpose_cyto,
        r_zxyz=r_zxyz,
        **osx.cytoplasm_settings(opt),
    )
    if 'Cytoplasm' in seg:
        yield Layer("labels", "Cell bodies", _labels(seg['Cytoplasm']), scale, group="CELLS",
                    translate=translate)
    n_cells = _n_labels(seg['Cytoplasm']) if 'Cytoplasm' in seg else 0
    if n_cells:
        yield Result("Overview", {"Cells": n_cells})
    n_reference = n_cells or n_nuclei

    yield step()
    seg = nh.segment_pcm(
        im_segmentation_stack=seg,
        stain_df=stain_df,
        cell_diameter=s.cell_diameter,
        r_zxyz=r_zxyz,
        pcm_thickness_factor=s.pcm_thickness_factor,
    )
    if 'PCM' in seg:
        yield Layer("labels", "PCM", _labels(seg['PCM']), scale, group="PCM", visible=False,
                    translate=translate)

    yield step()
    seg = nh.assign_channel_labels(im, im_segmentation_stack=seg, stain_df=stain_df)
    positivity = {}
    for condition in stain_complete_df.index:
        if condition in ("NUCLEI", "CYTOPLASM", "PCM") or condition not in seg:
            continue
        marker = stain_complete_df.loc[condition, "Marker"]
        yield Layer("labels", f"{condition} ({marker}) positive", _labels(seg[condition]), scale,
                    group="MARKERS", visible=False, translate=translate)
        positivity[f"{condition} ({marker}) positive"] = _percent(
            _n_labels(seg[condition]), n_reference)
    if positivity:
        yield Result("Marker positivity", positivity)

    yield step()
    seg = nh.detect_aggregates(
        seg, stain_df=stain_df, cell_diameter=s.cell_diameter, r_zxyz=r_zxyz,
        aggregate_distance_factor=s.aggregate_distance_factor)
    if 'Aggregates' in seg:
        yield Layer("labels", "Aggregates", _labels(seg['Aggregates']), scale,
                    group="AGGREGATES", visible=False, translate=translate)
        yield Result("Overview", {"Aggregates": _n_labels(seg['Aggregates'])})

    # ---- Cells 23-25: quantification -------------------------------------------
    yield step()
    # Some helpers read the stain tables from the module context (as in the notebook).
    nh.set_notebook_context(stain_df=stain_df, stain_complete_df=stain_complete_df)
    percell_mean_df, percell_std_df = nh.compute_percell_marker_intensity_df(
        seg, im, stain_complete_df=stain_complete_df)
    labels_df = nh.build_labels_df(
        seg, im,
        stain_complete_df=stain_complete_df, stain_df=stain_df,
        r_zX=r_zX, r_zY=r_zY, r_zZ=r_zZ, zooms=zooms,
        multilabel=s.multilabel,
        percell_mean_df=percell_mean_df, percell_std_df=percell_std_df,
        is_2d=is_2d,
    )
    nh.print_population_summary(labels_df, stain_complete_df=stain_complete_df, stain_df=stain_df)
    try:
        overview, table = _nuclei_population(labels_df, stain_df)
        yield Result("Overview", overview)
        if table is not None:
            yield Result("Marker positivity", table=table)
    except Exception as error:  # noqa: BLE001 - the summary must not stop the run
        print(f"Results summary not shown: {error}")
    labels_full_df = nh.build_full_labels_df(
        seg, im,
        stain_complete_df=stain_complete_df,
        r_zX=r_zX, r_zY=r_zY, r_zZ=r_zZ, zooms=zooms,
        percell_mean_df=percell_mean_df, percell_std_df=percell_std_df,
        is_2d=is_2d,
    )

    # ---- Cells 26, 29, 33: reports -------------------------------------------
    yield step()
    nh.export_quantification_to_excel(input_file, original_stain_complete_df, labels_full_df,
                                      output_dir=output_dir)
    nh.plot_marker_intensity_clouds(
        percell_mean_df,
        stain_complete_df=stain_complete_df,
        im_segmentation_stack=seg,
        r_xyz=r_zxyz,
        stain_df=stain_df,
        input_file=input_file,
        output_dir=output_dir,
        show=False,
        is_2d=is_2d,
    )
    plt.close("all")
    nh.build_histogram_report(
        seg, im,
        stain_df=stain_df,
        stain_complete_df=stain_complete_df,
        input_file=input_file,
        output_dir=output_dir,
        keep_png=False,
        show_plot=False,
    )

    # ---- Cells 30, 31, 34: 3D exports ------------------------------------------
    yield step()
    _exports(s, seg, labels_full_df, stain_df, stain_complete_df, input_file,
             (r_X, r_Y, r_Z), r_zxyz, zooms, output_dir, is_2d, fea_labels=seg)

    _write_run_record(s, input_file, output_dir, opt, voxel_size_used=[r_X, r_Y, r_Z],
                      nuclei_diameter_adapted=nuclei_diameter, skipped_steps=skipped_steps)
    yield from _final_results(started, output_dir)
    yield Finished(output_dir=output_dir, n_cells=int(len(labels_full_df)),
                   seconds=time.time() - started, summary=f"{len(labels_full_df)} cells")


def _exports(s, seg, labels_full_df, stain_df, stain_complete_df, input_file, r_xyz, r_zxyz,
             zooms, output_dir, is_2d, fea_labels):
    from helpers import notebook_helpers as nh

    if is_2d and (s.export_vtk or s.export_stl or s.export_fea):
        print("2D image: VTK, STL and FEA exports skipped (3D only).")
        return
    if not (s.export_vtk or s.export_stl or s.export_fea):
        print("No 3D export selected.")
        return
    if s.export_vtk:
        nh.build_vtk_volumes(
            seg, labels_full_df=labels_full_df, stain_complete_df=stain_complete_df,
            input_file=input_file, r_xyz=r_xyz, zoom_factors=zooms,
            output_dir=output_dir, live_counter=False)
    if s.export_stl:
        nh.export_marker_stl(
            seg, stain_df=stain_df, stain_complete_df=stain_complete_df,
            input_file=input_file, r_xyz=r_xyz, zoom_factors=zooms,
            output_dir=output_dir)
    if s.export_fea:
        nh.export_fea_mesh(fea_labels, input_file=input_file, r_zxyz=r_zxyz,
                           output_dir=output_dir)


# --------------------------------------------------------------------------
# LIVE/DEAD (NucleoSeg3D LD v1.2.3)
# --------------------------------------------------------------------------

def _load_ld_opt(s, osld):
    """The LIVE/DEAD settings of ``s.settings_version`` (LD v1.2.2: the best
    nuclei settings with the LIVE/DEAD changes; LD v1.2.3 on: the LIVE/DEAD
    settings file ``s.settings_path``, on top of its nuclei settings, taken
    from the settings folder when the app does not have them)."""
    if s.settings_version in ("1.2.2", "best") and not s.settings_path:
        if s.settings_version == "best":  # the newest LIVE/DEAD settings
            best = settings_versions("ld")[0]
            if best["path"]:
                return osld.load_ld_settings(s.custom_settings, ld_path=best["path"],
                                             path=_nuclei_settings_path(best["nuclei_version"]))
        return osld.load_ld_settings(s.custom_settings, ld_version="1.2.2")
    if not s.settings_path:
        raise ValueError(f"No LIVE/DEAD settings file for LD v{s.settings_version}.")
    record = json.loads(open(s.settings_path, encoding="utf-8").read())
    return osld.load_ld_settings(
        s.custom_settings, ld_path=s.settings_path,
        path=_nuclei_settings_path(str(record["nuclei_settings_version"])))


def _nuclei_settings_path(version):
    """The nuclei settings file of ``version`` when it is only in the
    settings folder (None = the app's own file)."""
    for v in settings_versions("nuclei"):
        if v["version"] == version:
            return v["path"] if v["source"] == "added" else None
    raise ValueError(f"The LIVE/DEAD settings need the nuclei settings v{version} "
                     f"(optimal_settings_v{version}.json): copy it into the settings "
                     f"folder {user_settings_dir()}.")


def _ld_filter(s, opt, osld):
    """The bright-signal filter (`ld_binary_threshold` keyword arguments) and
    whether it was set in the panel: the LIVE/DEAD settings file's values
    (LD v1.2.3 on), or the panel's when ``s.ld_filter_by_hand`` or the
    settings have none (LD v1.2.2). The depth correction of the filter stays
    the settings' value."""
    validated = osld.ld_filter_settings(opt)
    if validated is not None and not s.ld_filter_by_hand:
        return validated, False
    return {"min_brightness": s.ld_min_brightness, "edge_brightness": s.ld_edge_brightness,
            "min_snr": s.ld_min_snr,
            "depth_correction": (validated or {}).get("depth_correction", 0.0)}, True


def _run_ld(s, input_file, output_dir):
    import time

    import matplotlib.pyplot as plt

    from helpers import notebook_helpers as nh
    from helpers import optimal_settings_ld as osld
    from helpers.notebook_setup_helpers import resolve_stardist_flag

    started = time.time()
    step = _Steps(STEPS_LD)

    errors, _ = nh.validate_ld_stain_rows(s.stain_rows, [r["channel"] for r in s.stain_rows])
    if errors:
        raise ValueError("Stain table: " + " ".join(errors))
    stain_dict, localization = nh.ld_stain_rows_result(s.stain_rows)
    nuclear_conditions = [c for c, loc in localization.items() if loc == 'nuclear']
    with open(stain_table_file(s.name_setup, "ld"), "w", encoding="utf-8") as f:
        json.dump({"rows": s.stain_rows}, f, indent=2)
    print(f"stain_dict = {stain_dict}\nlocalization = {localization}\n"
          f"nuclear markers (nuclei segmentation) = {nuclear_conditions}")

    # ---- Cells 4-7: settings, image, stain table ---------------------------
    yield step()
    opt = _load_ld_opt(s, osld)
    trig_stardist = resolve_stardist_flag(s.trig_stardist)
    d = _load(s, input_file, opt, stain_dict)
    im, stain_df, translate, is_2d = d["im"], d["stain_df"], d["translate"], d["is_2d"]
    r_X, r_Y, r_Z = d["r_X"], d["r_Y"], d["r_Z"]
    scale_original = (r_Z, r_Y, r_X)
    yield from _channel_layers(im['Original image'], stain_df, "ORIGINAL", scale_original,
                               "ORIGINAL", translate)

    # ---- Cell 8: contrast, settings adapted to the image ------------------
    yield step()
    stain_df, stain_complete_df, original_stain_complete_df = nh.prepare_stain_settings(
        im['Original image'],
        stain_df=stain_df,
        name_setup=s.name_setup,
        use_setup=s.use_setup,
        calibrated_contrast=True,
        suggest_contrast=opt.get("suggest_contrast", False),
        r_xyz=(r_X, r_Y, r_Z),
    )
    osld.set_nuclear_contrast(im['Original image'], stain_complete_df,
                              original_stain_complete_df, opt, nuclear_conditions)
    osld.adapt_to_histograms(im['Original image'], stain_complete_df, opt, nuclear_conditions)
    if s.manual_contrast:
        confirmed = yield from _manual_contrast(
            s, im['Original image'], stain_complete_df, original_stain_complete_df,
            scale_original, translate, "The nuclear markers")
        if not confirmed:
            return
    print(stain_complete_df.to_string())
    nuclei_diameter, zooms, adapt_changes = osld.adapt_to_image(
        im['Original image'], stain_complete_df, (r_Z, r_Y, r_X),
        s.nuclei_diameter, opt, nuclear_conditions, is_2d=is_2d)
    im = nh.reset_processing_steps(im)
    yield _settings_result(s, opt, nuclei_diameter, "LIVE/DEAD")

    # ---- Cells 9-14: processing --------------------------------------------
    im = yield from _processing(
        s, im, stain_complete_df, opt, d["meta"], zooms, step,
        correct_depth=lambda im: osld.correct_depth(im, stain_complete_df, opt,
                                                    nuclear_conditions, voxel_z=r_Z),
        remove_haze=lambda im, scale: osld.remove_haze(im, stain_complete_df, opt, scale,
                                                       nuclear_conditions),
        scale_original=scale_original, translate=translate)

    # ---- Cells 15-16: threshold (bright signal only), histograms --------------
    yield step()
    im, zooms, r_zX, r_zY, r_zZ, skipped_steps = nh.complete_skipped_steps(
        im, zoom_factors=zooms, r_xyz=(r_X, r_Y, r_Z))
    scale = (r_zZ, r_zY, r_zX)
    r_zxyz = (r_zX, r_zY, r_zZ)
    im = nh.run_threshold(
        im,
        stain_complete_df=stain_complete_df,
        nuclei_diameter=nuclei_diameter,
        cell_diameter=s.cell_diameter,
        r_zX=r_zX, r_zY=r_zY, r_zZ=r_zZ,
        threshold_method=opt["threshold_method"],
        global_threshold_weight=opt["global_threshold_weight"],
        sauvola_weight=opt["sauvola_weight"],
        nuclear_conditions=nuclear_conditions,
    )
    ld_filter, filter_by_hand = _ld_filter(s, opt, osld)
    print("Bright-signal filter (" + ("set in the panel" if filter_by_hand
                                      else f"LD v{opt['ld_settings_version']} settings")
          + "): " + ", ".join(f"{k} = {v}" for k, v in ld_filter.items()))
    im = nh.ld_binary_threshold(
        im, stain_complete_df, nuclei_diameter, r_zxyz,
        nuclear_conditions=nuclear_conditions,
        **ld_filter,
    )
    yield from _threshold_layers(im, stain_complete_df, scale, translate)
    ld_settings = {
        'Input LIVE file': s.live_file or '(stacked image)',
        'Input DEAD file': s.dead_file or '(stacked image)',
        'Localization': localization,
        'Nuclei diameter (um)': nuclei_diameter,
        'Cell diameter (um)': s.cell_diameter,
        'Use Cellpose (nuclei)': s.trig_cellpose,
        'Use StarDist (nuclei)': trig_stardist,
        'Use Cellpose (cell bodies)': s.trig_cellpose_cyto,
        'LIVE/DEAD optimal settings': f"v{opt['ld_settings_version']}",
        'LD min brightness': ld_filter['min_brightness'],
        'LD edge brightness': ld_filter['edge_brightness'],
        'LD min SNR': ld_filter['min_snr'],
        'LD depth correction': ld_filter['depth_correction'],
        'LD filter set in the app panel': filter_by_hand,
        'Min positive fraction': s.min_positive_fraction,
        'LIVE/DEAD rule': s.ld_rule,
        'Skipped processing steps': '; '.join(skipped_steps) or 'none',
        'Run from': 'NucleoSeg3D desktop app',
        **osld.settings_for_report(opt, adapt_changes),
    }
    nh.export_channel_histograms(
        im, stain_complete_df, input_file,
        ROI_print=d["ROI_print"], lazy_loading_used=d["used_lazy_loading"],
        name_setup=s.name_setup,
        nuclei_diameter=nuclei_diameter, cell_diameter=s.cell_diameter,
        zoom_factors=zooms, scale_factor=opt["scale_factor"],
        trig_cellpose=s.trig_cellpose, trig_stardist=trig_stardist,
        trig_cellpose_cyto=s.trig_cellpose_cyto,
        multilabel=s.multilabel,
        sigma=opt["sigma"], num_plateaus=opt["num_plateaus"],
        plateau_factor=opt["plateau_factor"], threshold_method=opt["threshold_method"],
        global_threshold_weight=opt["global_threshold_weight"],
        sauvola_weight=opt["sauvola_weight"],
        nuclei_split_config=opt["nuclei_split_config"],
        aggregate_distance_factor=None,  # no aggregates / PCM in the LIVE/DEAD analysis
        output_dir=output_dir,
        extra_params=ld_settings,
    )

    # ---- Cells 17-19: segmentation, LIVE/DEAD call -------------------------------
    yield step()
    seg = nh.segment_ld_nuclei(
        im,
        stain_df=stain_df,
        localization=localization,
        r_zxyz=r_zxyz,
        nuclei_diameter=nuclei_diameter,
        trig_stardist=trig_stardist,
        trig_cellpose=s.trig_cellpose,
        **osld.nuclei_settings(opt),
    )
    yield Layer("labels", "Nuclei", _labels(seg['Nuclei']), scale, group="NUCLEI",
                translate=translate)
    yield Result("Overview", {"Nuclei (nuclear markers)": _n_labels(seg['Nuclei'])})

    yield step()
    seg, stain_complete_df = nh.segment_ld_cells(
        im,
        im_segmentation_stack=seg,
        stain_df=stain_df,
        stain_complete_df=stain_complete_df,
        localization=localization,
        r_zxyz=r_zxyz,
        nuclei_diameter=nuclei_diameter,
        cell_diameter=s.cell_diameter,
        trig_cellpose_cyto=s.trig_cellpose_cyto,
        **osld.cell_body_settings(opt),
    )
    stained = seg.get('Nuclei (stained)')
    if stained is not None:
        yield Layer("labels", "Nuclei", _labels(stained), scale, group="NUCLEI",
                    translate=translate)
        estimated = np.where(stained > 0, 0, seg['Nuclei']).astype(np.int32)
        if np.any(estimated):
            yield Layer("labels", "Nuclei (estimated)", estimated, scale, group="NUCLEI",
                        visible=False, translate=translate)
    yield Layer("labels", "Cells", _labels(seg['Cytoplasm']), scale, group="CELLS",
                translate=translate)
    cells_values = {"Cells": _n_labels(seg['Cytoplasm'])}
    if stained is not None:
        cells_values["Cells with a stained nucleus"] = _n_labels(stained)
    yield Result("Overview", cells_values)

    yield step()
    seg, ld_cells_df = nh.classify_live_dead(
        im,
        im_segmentation_stack=seg,
        stain_df=stain_df,
        localization=localization,
        r_zxyz=r_zxyz,
        min_positive_fraction=s.min_positive_fraction,
        ld_rule=s.ld_rule,
    )
    status = seg.get('Status')
    if status is not None:
        for value, name, colormap in ((1, 'LIVE', 'green'), (2, 'DEAD', 'red'),
                                      (3, nh.LD_UNCLASSIFIED, 'gray')):
            if value == 3 and not np.any(status == 3):
                continue
            yield Layer("image", f"{name} cells (call)", (status == value).astype(np.uint8),
                        scale, group="CALL", colormap=colormap, opacity=0.5,
                        contrast_limits=(0, 1), translate=translate)
    try:
        counts = nh._ld_counts(ld_cells_df)
        call = {"Cells": counts["total"],
                "LIVE": _percent(counts["LIVE"], counts["total"]),
                "DEAD": _percent(counts["DEAD"], counts["total"])}
        if counts[nh.LD_UNCLASSIFIED]:
            call["UNCLASSIFIED"] = _percent(counts[nh.LD_UNCLASSIFIED], counts["total"])
        call["Viability LIVE / (LIVE + DEAD)"] = (
            f"{counts['viability']:.1f} %" if np.isfinite(counts["viability"]) else "n/a")
        call["Rule"] = s.ld_rule
        yield Result("LIVE/DEAD call", call)
        if len(ld_cells_df):
            yield Result("Populations", table=nh._ld_status_table(ld_cells_df))
    except Exception as error:  # noqa: BLE001 - the summary must not stop the run
        print(f"LIVE/DEAD summary not shown: {error}")

    # ---- Cells 21-23: quantification ---------------------------------------------
    yield step()
    nh.set_notebook_context(stain_df=stain_df, stain_complete_df=stain_complete_df)
    percell_mean_df, percell_std_df = nh.compute_percell_marker_intensity_df(
        seg, im, stain_complete_df=stain_complete_df)
    nh.build_labels_df(
        seg, im,
        stain_complete_df=stain_complete_df,
        stain_df=stain_df,
        r_zX=r_zX, r_zY=r_zY, r_zZ=r_zZ,
        zooms=zooms,
        multilabel=s.multilabel,
        percell_mean_df=percell_mean_df,
        percell_std_df=percell_std_df,
        is_2d=is_2d,
    )
    nh.print_ld_summary(ld_cells_df, stain_df=stain_df)
    labels_full_df = nh.build_full_labels_df(
        seg, im,
        stain_complete_df=stain_complete_df,
        r_zX=r_zX, r_zY=r_zY, r_zZ=r_zZ,
        zooms=zooms,
        percell_mean_df=percell_mean_df,
        percell_std_df=percell_std_df,
        is_2d=is_2d,
    )

    # ---- Cells 24-28, 32: reports ------------------------------------------------
    yield step()
    nh.build_histogram_report(
        seg, im,
        stain_df=stain_df,
        stain_complete_df=stain_complete_df,
        input_file=input_file,
        output_dir=output_dir,
        keep_png=False,
        show_plot=False,
    )
    for plot, suffix in (
            (lambda: nh.plot_ld_spatial_distributions(
                ld_cells_df, stain_complete_df=stain_complete_df,
                volume_shape=im['Filtered image'].shape, r_zxyz=r_zxyz), "_ld_spatial.png"),
            (lambda: nh.plot_ld_size_distributions(
                ld_cells_df, stain_complete_df=stain_complete_df), "_ld_sizes.png")):
        try:
            _save_figure(plot(), input_file, output_dir, suffix)
        except Exception as error:  # a plot must not stop the run
            print(f"Plot {suffix} not saved: {error}")
    nh.plot_live_dead_classification(ld_cells_df, stain_complete_df=stain_complete_df,
                                     input_file=input_file, output_dir=output_dir, show=False)
    plt.close("all")
    nh.plot_marker_intensity_clouds(
        percell_mean_df,
        stain_complete_df=stain_complete_df,
        im_segmentation_stack=seg,
        r_xyz=r_zxyz,
        stain_df=stain_df,
        input_file=input_file,
        output_dir=output_dir,
        show=False,
        is_2d=is_2d,
    )
    plt.close("all")
    nh.export_live_dead_to_excel(input_file, original_stain_complete_df, ld_cells_df,
                                 parameters=ld_settings, output_dir=output_dir)

    # ---- Cells 29, 30, 33: 3D exports ------------------------------------------
    yield step()
    # FEA: the whole cells (many nuclei are estimated), as in the LD notebook
    _exports(s, seg, labels_full_df, stain_df, stain_complete_df, input_file,
             (r_X, r_Y, r_Z), r_zxyz, zooms, output_dir, is_2d,
             fea_labels={'Nuclei': seg['Cytoplasm']})

    counts = ld_cells_df['Status'].value_counts() if len(ld_cells_df) else {}
    n_live, n_dead = int(counts.get('LIVE', 0)), int(counts.get('DEAD', 0))
    viability = f"{100.0 * n_live / (n_live + n_dead):.1f} %" if n_live + n_dead else "n/a"
    _write_run_record(s, input_file, output_dir, opt, voxel_size_used=[r_X, r_Y, r_Z],
                      nuclei_diameter_adapted=nuclei_diameter, skipped_steps=skipped_steps,
                      live_cells=n_live, dead_cells=n_dead)
    yield from _final_results(started, output_dir)
    yield Finished(output_dir=output_dir, n_cells=int(len(ld_cells_df)),
                   seconds=time.time() - started,
                   summary=f"{len(ld_cells_df)} cells: {n_live} LIVE, {n_dead} DEAD, "
                           f"viability {viability}")
