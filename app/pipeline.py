"""The NucleoSeg3D single-file pipeline (notebook v1.6.41, Cells 5-34) without Jupyter.

`run_pipeline` is a generator: it runs the same helper calls as the notebook,
in the same order and with the same validated settings, and *yields* events
the GUI shows while the processing goes on:

- `Step`: a new step starts (for the progress bar and the status line);
- `Layer`: an image or labels layer to add to napari (each processing stage,
  the threshold islands, the nuclei, cells, PCM, markers, aggregates);
- `Finished`: the run is over (where the outputs are, how many cells).

It runs in a worker thread (napari ``create_worker``); the GUI adds the
layers on the main thread. Nothing here touches Qt or napari.

Differences from the notebook (prototype):

- the marker contrast is always the calibrated one (``calibrated_contrast =
  True``): the napari window to set it by hand blocks, it is not available yet;
- the interactive ROI is not available (the ROI is typed in the panel);
- the inline plots of Cells 24-29 are not drawn; the marker-intensity cloud
  is saved as PNG, as in the batch mode;
- the single-cell VTK export (Cell 32) is not available.
"""

from __future__ import annotations

import gc
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime

import numpy as np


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


@dataclass
class Finished:
    output_dir: str
    n_cells: int
    seconds: float


# --------------------------------------------------------------------------
# Settings of one run (what the notebook asks in Cells 3-5)
# --------------------------------------------------------------------------

@dataclass
class RunSettings:
    input_file: str
    output_dir: str
    stain_rows: list                       # the stain table (see helpers.validate_stain_rows)
    roi: tuple = (0, 0, 0, 0, 0, 0)        # [x0, x1, y0, y1, z0, z1]; 0 = full range
    voxel_size: tuple = (None, None, None)  # (X, Y, Z) um, used only where the file has none
    name_setup: str = "experiment"
    use_setup: bool = True
    nuclei_diameter: float = 8.0
    cell_diameter: float = 20.0
    trig_cellpose: bool = False
    trig_stardist: bool = False
    trig_cellpose_cyto: bool = False
    multilabel: bool = True
    aggregate_distance_factor: float = 0.05
    pcm_thickness_factor: float = 0.05
    export_vtk: bool = False
    export_stl: bool = False
    export_fea: bool = False
    custom_settings: dict = field(default_factory=dict)


STEPS = (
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


def read_file_info(input_file):
    """Channels, voxel size and shape of a file, without reading its pixels.

    Returns a dict: ``channels`` (names, as the stain table needs them),
    ``voxel_size`` (X, Y, Z in um; None where the file has none),
    ``shape`` (Z, Y, X, C) and ``is_2d``.
    """
    from helpers import notebook_helpers as nh

    meta = nh.open_image_file(input_file)
    file_meta = nh.read_file_metadata(input_file, meta)
    channels = [str(c) for c in (file_meta.get("channels") or [])]
    shape = tuple(int(v) for v in meta.shape)          # (T, C, Z, Y, X)
    n_c, n_z, n_y, n_x = shape[-4:]
    sizes = meta.physical_pixel_sizes
    voxel = tuple(float(v) if v else None for v in (sizes.X, sizes.Y, sizes.Z))
    return {"channels": channels, "voxel_size": voxel, "shape": (n_z, n_y, n_x, n_c),
            "is_2d": n_z == 1, "date": file_meta.get("date")}


# --------------------------------------------------------------------------
# The pipeline
# --------------------------------------------------------------------------

def _channel_layers(image_zyxc, stain_table, prefix, scale, group, visible=True):
    """One image layer per channel, named and coloured as in the notebook viewers."""
    from helpers.notebook_helpers import _napari_colormap

    for c in range(image_zyxc.shape[3]):
        condition = stain_table.index[c]
        marker = stain_table["Marker"].iloc[c]
        yield Layer("image", f"{prefix} {condition} ({marker})", image_zyxc[..., c], scale,
                    group=group, colormap=_napari_colormap(stain_table["Color"].iloc[c]),
                    visible=visible)


def _labels(data):
    data = np.asarray(data)
    return data if np.issubdtype(data.dtype, np.integer) else data.astype(np.int32)


def run_pipeline(s: RunSettings):
    """Run the whole single-file pipeline; yields `Step`, `Layer` and `Finished`."""
    import matplotlib.pyplot as plt

    output_dir = os.path.abspath(s.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    # The setup files (<name_setup>_setup.csv) are written to the working
    # folder, as in the notebook: here that is the output folder.
    previous_cwd = os.getcwd()
    os.chdir(output_dir)
    try:
        yield from _run(s, os.path.abspath(s.input_file), output_dir)
    finally:
        os.chdir(previous_cwd)
        plt.close("all")
        gc.collect()


def _run(s, input_file, output_dir):
    import time

    import matplotlib.pyplot as plt
    from scipy import ndimage as ndi

    from helpers import notebook_helpers as nh
    from helpers import optimal_settings as osx
    from helpers.notebook_setup_helpers import resolve_stardist_flag

    started = time.time()
    total = len(STEPS)
    step_no = iter(range(1, total + 1))

    def step():
        n = next(step_no)
        plt.close("all")  # the helpers draw a histogram per step; nothing shows them here
        print(f"\n=== {n}/{total}. {STEPS[n - 1]} ===")
        return Step(n, total, STEPS[n - 1])

    errors, _ = nh.validate_stain_rows(s.stain_rows, [r["channel"] for r in s.stain_rows])
    if errors:
        raise ValueError("Stain table: " + " ".join(errors))
    stain_dict, cyto_markers, membrane_markers = nh.stain_rows_result(s.stain_rows)
    with open(f"{s.name_setup}_stain_dict.json", "w", encoding="utf-8") as f:
        json.dump({"rows": s.stain_rows}, f, indent=2)
    print(f"stain_dict = {stain_dict}\ncyto_markers = {cyto_markers}\n"
          f"membrane_markers = {membrane_markers}")

    # ---- Cells 4-5: settings, image -------------------------------------
    yield step()
    opt = osx.load_optimal_settings(s.custom_settings, version="best")
    trig_stardist = resolve_stardist_flag(s.trig_stardist)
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

    # ---- Cell 7: image stack, stain table --------------------------------
    im, _, _, _, _, stain_df, _ = nh.prepare_and_preview(
        img, s.nuclei_diameter, s.cell_diameter, stain_dict, file_meta,
        napari_module=None, r_xyz=(r_X, r_Y, r_Z), show_viewer=False)
    del img
    scale_original = (r_Z, r_Y, r_X)
    yield from _channel_layers(im['Original image'], stain_df, "ORIGINAL", scale_original,
                               group="ORIGINAL")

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
    print(stain_complete_df.to_string())
    nuclei_diameter, zooms, cyto_factor, adapt_changes = osx.adapt_to_image(
        im['Original image'], stain_complete_df, (r_Z, r_Y, r_X),
        s.nuclei_diameter, s.cell_diameter, opt, is_2d=is_2d)
    im = nh.reset_processing_steps(im)

    # ---- Cells 9-14: processing --------------------------------------------
    yield step()
    im = osx.correct_depth(im, stain_complete_df, opt, voxel_z=r_Z)
    im = nh.run_normalize(im, stain_complete_df=stain_complete_df)
    yield from _channel_layers(im['Normalized image'], stain_complete_df, "NORMALIZED",
                               scale_original, group="NORMALIZED")

    yield step()
    im, r_zX, r_zY, r_zZ = nh.run_resample(
        im, stain_complete_df=stain_complete_df, zoom_factors=zooms, meta=meta,
        edge_mode=opt["resample_edge_mode"])
    scale = (r_zZ, r_zY, r_zX)
    print(f"Voxel size after resampling: [{r_zX:.4g}, {r_zY:.4g}, {r_zZ:.4g}] um")
    yield from _channel_layers(im['Zoomed image'], stain_complete_df, "ZOOMED", scale,
                               group="ZOOMED")

    yield step()
    im = nh.run_denoise(im, stain_complete_df=stain_complete_df)
    im = osx.remove_haze(im, stain_complete_df, opt, scale)
    yield from _channel_layers(im['Denoised image'], stain_complete_df, "DENOISED", scale,
                               group="DENOISED")

    yield step()
    im = nh.run_contrast_gamma(im, stain_complete_df=stain_complete_df)
    yield from _channel_layers(im['Adjusted image'], stain_complete_df, "CORRECTED", scale,
                               group="CORRECTED")

    yield step()
    im = nh.run_smooth(im, stain_complete_df=stain_complete_df, sigma=opt["sigma"])
    yield from _channel_layers(im['Filtered image'], stain_complete_df, "FILTERED", scale,
                               group="FILTERED")

    yield step()
    im = nh.run_equalize(im, stain_complete_df=stain_complete_df,
                         num_plateaus=opt["num_plateaus"], plateau_factor=opt["plateau_factor"])
    yield from _channel_layers(im['Equalized image'], stain_complete_df, "EQ", scale,
                               group="EQ")

    # ---- Cells 15-16: threshold, histograms ----------------------------------
    yield step()
    im, zooms, r_zX, r_zY, r_zZ, skipped_steps = nh.complete_skipped_steps(
        im, zoom_factors=zooms, r_xyz=(r_X, r_Y, r_Z))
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
    for c in range(im['Threshold image'].shape[3]):
        condition = stain_complete_df.index[c]
        marker = stain_complete_df["Marker"].iloc[c]
        islands, _ = ndi.label(im['Threshold image'][..., c] > 0)
        yield Layer("labels", f"Thresh islands {condition} ({marker})", islands.astype(np.int32),
                    scale, group="THRESHOLD")
    nh.export_channel_histograms(
        im, stain_complete_df, input_file,
        ROI_print=ROI_print, lazy_loading_used=used_lazy_loading,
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
        yield Layer("labels", "Nuclei", _labels(seg['Nuclei']), scale, group="NUCLEI")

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
        yield Layer("labels", "Cell bodies", _labels(seg['Cytoplasm']), scale, group="CELLS")

    yield step()
    seg = nh.segment_pcm(
        im_segmentation_stack=seg,
        stain_df=stain_df,
        cell_diameter=s.cell_diameter,
        r_zxyz=r_zxyz,
        pcm_thickness_factor=s.pcm_thickness_factor,
    )
    if 'PCM' in seg:
        yield Layer("labels", "PCM", _labels(seg['PCM']), scale, group="PCM", visible=False)

    yield step()
    seg = nh.assign_channel_labels(im, im_segmentation_stack=seg, stain_df=stain_df)
    for condition in stain_complete_df.index:
        if condition in ("NUCLEI", "CYTOPLASM", "PCM") or condition not in seg:
            continue
        marker = stain_complete_df.loc[condition, "Marker"]
        yield Layer("labels", f"{condition} ({marker}) positive", _labels(seg[condition]), scale,
                    group="MARKERS", visible=False)

    yield step()
    seg = nh.detect_aggregates(
        seg, stain_df=stain_df, cell_diameter=s.cell_diameter, r_zxyz=r_zxyz,
        aggregate_distance_factor=s.aggregate_distance_factor)
    if 'Aggregates' in seg:
        yield Layer("labels", "Aggregates", _labels(seg['Aggregates']), scale,
                    group="AGGREGATES", visible=False)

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
    if is_2d and (s.export_vtk or s.export_stl or s.export_fea):
        print("2D image: VTK, STL and FEA exports skipped (3D only).")
    elif not (s.export_vtk or s.export_stl or s.export_fea):
        print("No 3D export selected.")
    if s.export_vtk and not is_2d:
        nh.build_vtk_volumes(
            seg, labels_full_df=labels_full_df, stain_complete_df=stain_complete_df,
            input_file=input_file, r_xyz=(r_X, r_Y, r_Z), zoom_factors=zooms,
            output_dir=output_dir, live_counter=False)
    if s.export_stl and not is_2d:
        nh.export_marker_stl(
            seg, stain_df=stain_df, stain_complete_df=stain_complete_df,
            input_file=input_file, r_xyz=(r_X, r_Y, r_Z), zoom_factors=zooms,
            output_dir=output_dir)
    if s.export_fea and not is_2d:
        nh.export_fea_mesh(seg, input_file=input_file, r_zxyz=r_zxyz, output_dir=output_dir)

    # The settings of this run, next to the results.
    settings_path = os.path.join(output_dir, nh._image_stem(input_file) + "_app_settings.json")
    record = asdict(s)
    record.update(date=datetime.now().isoformat(timespec="seconds"),
                  settings_version=opt.get("_version"),
                  voxel_size_used=[r_X, r_Y, r_Z],
                  nuclei_diameter_adapted=nuclei_diameter,
                  skipped_steps=skipped_steps)
    with open(settings_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=str)
    print(f"Run settings saved at: {settings_path}")

    yield Finished(output_dir=output_dir, n_cells=int(len(labels_full_df)),
                   seconds=time.time() - started)
