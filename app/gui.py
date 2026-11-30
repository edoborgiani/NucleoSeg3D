"""NucleoSeg3D desktop app: the notebook pipeline in one napari window.

A settings panel is docked on the right of napari:

1. Choose the image and press **Read file**: the channels and the voxel size
   are read from the file and the stain table is filled in (or loaded from
   ``<name_setup>_stain_dict.json`` in the output folder).
2. Check the stain table and the settings, press **Run**: the pipeline of
   the notebook (v1.6.41, validated settings) runs in the background and
   every step appears in napari as soon as it is done (original channels,
   normalized, resampled, denoised, contrast, smoothed, equalized, threshold
   islands, nuclei, cell bodies, PCM, marker-positive cells, aggregates).
   The outputs (Excel, PDF, histograms, optional VTK/STL/FEA) are written to
   the output folder.

The processing is done by ``app/pipeline.py``, which calls the same helpers
(``helpers/``) as the notebook.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import traceback
import warnings

# The helpers draw a histogram at every step; no window should open for them
# (and they run in a worker thread). Set before anything imports pyplot.
import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message=".*non-interactive.*cannot be shown")

import napari  # noqa: E402
from napari.qt.threading import create_worker  # noqa: E402
from qtpy.QtCore import QObject, Qt, Signal  # noqa: E402
from qtpy.QtGui import QTextCursor  # noqa: E402
from qtpy.QtWidgets import (  # noqa: E402
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app import pipeline  # noqa: E402
from helpers import notebook_helpers as nh  # noqa: E402

APP_NAME = "NucleoSeg3D"
APP_VERSION = "1.6.41"

IMAGE_FILTER = ("Microscopy images (" + " ".join(f"*{e}" for e in nh.SUPPORTED_IMAGE_EXTENSIONS)
                + ");;All files (*)")
DEFAULT_OUTPUT_NAME = "NucleoSeg3D_output"

# Layer groups of the processing stages: only the latest one is shown.
IMAGE_STAGES = ("ORIGINAL", "NORMALIZED", "ZOOMED", "DENOISED", "CORRECTED", "FILTERED", "EQ")


# --------------------------------------------------------------------------
# Log: everything the helpers print goes to the panel
# --------------------------------------------------------------------------

class LogStream(QObject):
    """File-like object that forwards text to a Qt signal (thread safe)."""

    text_written = Signal(str)

    def __init__(self, original=None):
        super().__init__()
        self._original = original

    def write(self, text):
        if text:
            self.text_written.emit(str(text))
            if self._original is not None:
                try:
                    self._original.write(text)
                except Exception:
                    pass
        return len(text) if text else 0

    def flush(self):
        if self._original is not None:
            try:
                self._original.flush()
            except Exception:
                pass

    def isatty(self):
        return False


# --------------------------------------------------------------------------
# Small widget factories
# --------------------------------------------------------------------------

def _double(value, minimum, maximum, decimals=2, step=1.0, suffix="", tooltip=""):
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    if suffix:
        box.setSuffix(f" {suffix}")
    box.setToolTip(tooltip)
    return box


def _int(value, minimum, maximum, tooltip=""):
    box = QSpinBox()
    box.setRange(minimum, maximum)
    box.setValue(value)
    box.setToolTip(tooltip)
    return box


def _available(module):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


class PathField(QWidget):
    """A line edit with a browse button, for a file or a folder."""

    def __init__(self, placeholder, kind="file", tooltip=""):
        super().__init__()
        self.kind = kind
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.setToolTip(tooltip)
        button = QToolButton()
        button.setText("…")
        button.setToolTip("Browse")
        button.clicked.connect(self._browse)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.edit)
        layout.addWidget(button)

    def _browse(self):
        start = self.text() or os.path.expanduser("~")
        if self.kind == "folder":
            path = QFileDialog.getExistingDirectory(self, "Choose the output folder", start)
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Choose an image", start, IMAGE_FILTER)
        if path:
            self.edit.setText(os.path.normpath(path))

    def text(self):
        return self.edit.text().strip().strip('"')


# --------------------------------------------------------------------------
# Stain table (the Qt version of the notebook's Cell 5 table)
# --------------------------------------------------------------------------

class StainTable(QWidget):
    """One row per condition: name, marker, channel, colour, intracellular /
    membrane ticks. NUCLEI and CYTOPLASM are fixed rows. Checked with the same
    rules as the notebook (``helpers.validate_stain_rows``)."""

    COLUMNS = ("Condition", "Marker", "Channel", "Color", "Intracellular", "Membrane")
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.channels = []
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        header = self.table.horizontalHeader()
        for col in range(len(self.COLUMNS)):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setMinimumHeight(150)
        self.table.itemChanged.connect(self._item_changed)

        add = QPushButton("Add stain")
        add.clicked.connect(lambda: self._add_row(self._new_row()))
        remove = QPushButton("Remove stain")
        remove.clicked.connect(self._remove_selected)
        self.status = QLabel()
        self.status.setWordWrap(True)

        buttons = QHBoxLayout()
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        layout.addWidget(self.status)
        self.changed.connect(self._update_status)
        self._load_notes = []
        self._update_status()

    # ---- content ------------------------------------------------------

    def set_rows(self, channels, rows, notes=()):
        self.channels = list(channels)
        self._load_notes = list(notes)
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for row in rows:
            self._add_row(row, emit=False)
        self.table.blockSignals(False)
        self.changed.emit()

    def _new_row(self):
        taken = {r["condition"] for r in self.rows()}
        n = 1
        while f"STAIN_{n}" in taken:
            n += 1
        return dict(condition=f"STAIN_{n}", marker="", channel=nh._STAIN_NO_CHANNEL,
                    color=nh.STAIN_COLORS[n % len(nh.STAIN_COLORS)], intracellular=False,
                    membrane=False)

    def _add_row(self, row, emit=True):
        fixed = row["condition"] in nh._STAIN_FIXED_CONDITIONS
        r = self.table.rowCount()
        self.table.blockSignals(True)
        self.table.insertRow(r)

        condition = QTableWidgetItem(row["condition"])
        if fixed:
            condition.setFlags(Qt.ItemIsEnabled)
            font = condition.font()
            font.setBold(True)
            condition.setFont(font)
        self.table.setItem(r, 0, condition)
        self.table.setItem(r, 1, QTableWidgetItem(row.get("marker", "")))

        channel = QComboBox()
        channel.addItems([nh._STAIN_NO_CHANNEL] + self.channels)
        value = row.get("channel", nh._STAIN_NO_CHANNEL)
        channel.setCurrentText(value if value in self.channels else nh._STAIN_NO_CHANNEL)
        channel.currentIndexChanged.connect(lambda _: self.changed.emit())
        self.table.setCellWidget(r, 2, channel)

        color = QComboBox()
        color.addItems(list(nh.STAIN_COLORS))
        value = row.get("color", "white")
        color.setCurrentText(value if value in nh.STAIN_COLORS else "white")
        color.currentIndexChanged.connect(lambda _: self.changed.emit())
        self.table.setCellWidget(r, 3, color)

        membrane = bool(row.get("membrane")) and not fixed
        for col, checked in ((4, bool(row.get("intracellular")) and not fixed and not membrane),
                             (5, membrane)):
            item = QTableWidgetItem()
            # NUCLEI / CYTOPLASM: no tick (greyed out)
            item.setFlags(Qt.NoItemFlags if fixed else (Qt.ItemIsUserCheckable | Qt.ItemIsEnabled))
            item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            self.table.setItem(r, col, item)
        self.table.blockSignals(False)
        if emit:
            self.changed.emit()

    def _remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            if self.table.item(r, 0).text() in nh._STAIN_FIXED_CONDITIONS:
                continue  # NUCLEI and CYTOPLASM stay (set their channel to 'no')
            self.table.removeRow(r)
        self.changed.emit()

    def _item_changed(self, item):
        # A marker is either intracellular or membrane, not both.
        if item.column() in (4, 5) and item.checkState() == Qt.Checked:
            other = self.table.item(item.row(), 9 - item.column())
            if other is not None and other.checkState() == Qt.Checked:
                other.setCheckState(Qt.Unchecked)
        self._load_notes = []
        self.changed.emit()

    def rows(self):
        out = []
        for r in range(self.table.rowCount()):
            condition = self.table.item(r, 0).text().strip().upper()
            fixed = condition in nh._STAIN_FIXED_CONDITIONS
            out.append(dict(
                condition=condition,
                marker=(self.table.item(r, 1).text() if self.table.item(r, 1) else "").strip(),
                channel=self.table.cellWidget(r, 2).currentText(),
                color=self.table.cellWidget(r, 3).currentText(),
                intracellular=not fixed and self.table.item(r, 4).checkState() == Qt.Checked,
                membrane=not fixed and self.table.item(r, 5).checkState() == Qt.Checked,
            ))
        return out

    # ---- checks -------------------------------------------------------

    def validate(self):
        if not self.table.rowCount():
            return ["Read a file first (the stain table needs its channels)."], []
        return nh.validate_stain_rows(self.rows(), self.channels, self._load_notes)

    def _update_status(self):
        errors, notes = self.validate()
        if errors:
            text = "<span style='color:#e06c5a'><b>To fix:</b></span><br>" + "<br>".join(errors)
        else:
            text = "<span style='color:#5bb974'><b>Stain table OK.</b></span>"
        if notes:
            text += "<br><i>" + "<br>".join(notes) + "</i>"
        self.status.setText(text)


# --------------------------------------------------------------------------
# The panel
# --------------------------------------------------------------------------

class SegmentationPanel(QWidget):
    """Settings, Read file / Run, progress and log, docked in the napari window."""

    def __init__(self, viewer: napari.Viewer):
        super().__init__()
        self.viewer = viewer
        self._worker = None
        self._file_info = None
        self._file_read = None          # path the file info belongs to
        self._groups = {}               # layer group -> [layers] of the current run
        self._shown_stage = None
        self._build_ui()

    # ---- UI ------------------------------------------------------------

    def _build_ui(self):
        content = QWidget()
        layout = QVBoxLayout(content)

        # Files
        files = QGroupBox("1. Image")
        form = QFormLayout(files)
        self.input_path = PathField("microscopy image (.nd2, .tif, .czi, .lif, .oib)",
                                    tooltip="The image to analyse.")
        self.output_path = PathField(f"<image folder>/{DEFAULT_OUTPUT_NAME}", kind="folder",
                                     tooltip="Where the results, the stain table and the "
                                             "contrast setup are saved.")
        self.read_button = QPushButton("Read file")
        self.read_button.setToolTip("Read the channels and the voxel size (not the pixels).")
        self.read_button.clicked.connect(self.read_file)
        self.file_info = QLabel("No file read yet.")
        self.file_info.setWordWrap(True)
        form.addRow("Input image", self.input_path)
        form.addRow("Output folder", self.output_path)
        form.addRow(self.read_button)
        form.addRow(self.file_info)
        layout.addWidget(files)

        # Voxel size and ROI
        geometry = QGroupBox("Voxel size and region")
        grid = QGridLayout(geometry)
        self.voxel = {}
        for col, axis in enumerate("XYZ"):
            box = _double(0.0, 0.0, 1000.0, decimals=4, step=0.1, suffix="µm",
                          tooltip=f"{axis} voxel size. Filled in from the file; type it only "
                                  "if the file has none.")
            box.setSpecialValueText("from file")
            box.setEnabled(False)
            self.voxel[axis] = box
            grid.addWidget(QLabel(axis), 0, 2 * col)
            grid.addWidget(box, 0, 2 * col + 1)
        self.roi = {}
        for name in ("x0", "x1", "y0", "y1", "z0", "z1"):
            self.roi[name] = _int(0, 0, 1_000_000, tooltip="Region of interest in pixels / "
                                                           "slices; 0 = full range.")
        for row, axis in enumerate("xyz"):
            grid.addWidget(QLabel(f"ROI {axis}"), 1 + row, 0)
            grid.addWidget(self.roi[f"{axis}0"], 1 + row, 1, 1, 2)
            grid.addWidget(QLabel("to"), 1 + row, 3)
            grid.addWidget(self.roi[f"{axis}1"], 1 + row, 4, 1, 2)
        layout.addWidget(geometry)

        # Stain table
        stains = QGroupBox("2. Stain table")
        stains_layout = QVBoxLayout(stains)
        setup = QFormLayout()
        self.name_setup = QLineEdit("experiment")
        self.name_setup.setToolTip("Prefix of the stain table and contrast setup files "
                                   "(<name>_stain_dict.json, <name>_setup.csv).")
        self.use_setup = QCheckBox("Reuse the saved stain table and contrast")
        self.use_setup.setChecked(True)
        setup.addRow("Experiment name", self.name_setup)
        setup.addRow(self.use_setup)
        stains_layout.addLayout(setup)
        self.stain_table = StainTable()
        stains_layout.addWidget(self.stain_table)
        stains_layout.addWidget(QLabel("<i>Tick Intracellular or Membrane for the "
                                       "cytoplasm / membrane stains.</i>"))
        layout.addWidget(stains)

        # Sizes and method
        seg = QGroupBox("3. Segmentation")
        form = QFormLayout(seg)
        self.nuclei_diameter = _double(8.0, 0.1, 1000, suffix="µm",
                                       tooltip="Approximate nucleus diameter: only a starting "
                                               "value, the typical nucleus is measured in the image.")
        self.cell_diameter = _double(20.0, 0.1, 1000, suffix="µm", tooltip="Cell diameter.")
        self.method = QComboBox()
        self.method.addItem("Watershed (validated)", "watershed")
        self.method.addItem("Cellpose", "cellpose")
        self.method.addItem("StarDist", "stardist")
        for index, module in ((1, "cellpose"), (2, "stardist")):
            if not _available(module):
                self.method.model().item(index).setEnabled(False)
                self.method.setItemText(index, self.method.itemText(index) + " (not installed)")
        self.cellpose_cyto = QCheckBox("Cellpose for the cell bodies")
        self.cellpose_cyto.setEnabled(_available("cellpose"))
        form.addRow("Nucleus diameter", self.nuclei_diameter)
        form.addRow("Cell diameter", self.cell_diameter)
        form.addRow("Nuclei method", self.method)
        form.addRow(self.cellpose_cyto)
        layout.addWidget(seg)

        # Quantification and exports
        quant = QGroupBox("Quantification and exports")
        form = QFormLayout(quant)
        self.multilabel = QCheckBox("Multi-marker combinations in the summary")
        self.multilabel.setChecked(True)
        self.aggregate = _double(0.05, 0.0, 10.0, decimals=3, step=0.01, suffix="× cell diam.",
                                 tooltip="Cells closer than this form one aggregate.")
        self.pcm = _double(0.05, 0.0, 10.0, decimals=3, step=0.01, suffix="× cell diam.",
                           tooltip="Thickness of the pericellular matrix shell.")
        self.export_vtk = QCheckBox("VTK volumes (ParaView, slow)")
        self.export_stl = QCheckBox("STL mesh per marker (slow)")
        self.export_fea = QCheckBox("FEA mesh, Abaqus .inp (slow)")
        form.addRow(self.multilabel)
        form.addRow("Aggregate distance", self.aggregate)
        form.addRow("PCM thickness", self.pcm)
        form.addRow(self.export_vtk)
        form.addRow(self.export_stl)
        form.addRow(self.export_fea)
        layout.addWidget(quant)

        # Run
        run = QGroupBox("4. Run")
        run_layout = QVBoxLayout(run)
        buttons = QHBoxLayout()
        self.run_button = QPushButton("Run")
        self.run_button.setMinimumHeight(32)
        self.run_button.clicked.connect(self.run)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setMinimumHeight(32)
        self.stop_button.setEnabled(False)
        self.stop_button.setToolTip("Stop after the step in progress.")
        self.stop_button.clicked.connect(self.stop)
        buttons.addWidget(self.run_button, 3)
        buttons.addWidget(self.stop_button, 1)
        run_layout.addLayout(buttons)
        self.progress = QProgressBar()
        self.progress.setRange(0, len(pipeline.STEPS))
        self.progress.setValue(0)
        self.progress.setFormat("%v / %m")
        run_layout.addWidget(self.progress)
        self.status = QLabel("Choose an image and press Read file.")
        self.status.setWordWrap(True)
        run_layout.addWidget(self.status)
        layout.addWidget(run)

        # Log
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(180)
        self.log.setMaximumBlockCount(20000)
        self.log.setPlaceholderText("Messages appear here.")
        layout.addWidget(QLabel("Log"))
        layout.addWidget(self.log)
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self.setMinimumWidth(460)

    def append_log(self, text):
        self.log.moveCursor(QTextCursor.End)
        self.log.insertPlainText(text)
        self.log.ensureCursorVisible()

    def _set_busy(self, busy, message=""):
        self.read_button.setEnabled(not busy)
        self.run_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        if message:
            self.status.setText(message)

    # ---- paths ---------------------------------------------------------

    def _output_dir(self):
        input_file = self.input_path.text()
        if self.output_path.text():
            return self.output_path.text()
        return os.path.join(os.path.dirname(os.path.abspath(input_file)), DEFAULT_OUTPUT_NAME)

    def _check_input(self):
        path = self.input_path.text()
        if not path:
            raise UserError("Choose an input image first.")
        if not os.path.isfile(path):
            raise UserError(f"The input image does not exist:\n{path}")
        return os.path.abspath(path)

    # ---- background work ----------------------------------------------

    def _on_error(self, error):
        if isinstance(error, UserError):
            message = str(error)
        else:
            message = f"{type(error).__name__}: {error}"
            print("".join(traceback.format_exception(type(error), error, error.__traceback__)))
        self.status.setText("Error - see the log.")
        QMessageBox.critical(self, APP_NAME, message)

    def _guard(self, function):
        try:
            function()
        except Exception as error:  # noqa: BLE001 - shown to the user
            self._on_error(error)

    # ---- 1. read file --------------------------------------------------

    def read_file(self):
        self._guard(self._read_file)

    def _read_file(self):
        path = self._check_input()
        print(f"\n=== Read file: {os.path.basename(path)} ===")
        worker = create_worker(pipeline.read_file_info, path, _start_thread=False)
        worker.returned.connect(lambda info: self._guard(lambda: self._file_read_done(path, info)))
        worker.errored.connect(self._on_error)
        worker.finished.connect(lambda: self._set_busy(False))
        self._worker = worker
        self._set_busy(True, "Reading the file…")
        self.stop_button.setEnabled(False)
        worker.start()

    def _file_read_done(self, path, info):
        self._file_info, self._file_read = info, path
        z, y, x, c = info["shape"]
        print(f"Shape (Z, Y, X, C) = {info['shape']}, voxel size (X, Y, Z) = "
              f"{info['voxel_size']} um, channels: {info['channels']}")
        self.file_info.setText(
            f"{'2D' if info['is_2d'] else '3D'} image, {x} × {y} px"
            + ("" if info["is_2d"] else f" × {z} slices") + f", {c} channel(s): "
            + ", ".join(info["channels"] or ["(no names)"]))
        for axis, value in zip("XYZ", info["voxel_size"]):
            box = self.voxel[axis]
            needed = value is None and not (axis == "Z" and info["is_2d"])
            box.setEnabled(needed)
            box.setSpecialValueText("from file" if not needed else "")
            box.setMinimum(0.0 if not needed else 0.0001)
            box.setValue(value if value is not None else (0.0 if not needed else 1.0))
            box.setToolTip(f"{axis} voxel size read from the file." if not needed else
                           f"The file has no {axis} voxel size: type it here (µm).")
        if not info["channels"]:
            raise UserError("No channel names found in the file metadata: the stain table "
                            "cannot be filled in.")

        rows, notes = None, []
        if self.use_setup.isChecked():
            saved = os.path.join(self._output_dir(), f"{self.name_setup.text().strip()}_stain_dict.json")
            rows, notes = nh.load_saved_stain_rows(saved, info["channels"])
        self.stain_table.set_rows(info["channels"], rows or nh._default_stain_rows(info["channels"]),
                                  notes)
        missing = [a for a in "XYZ" if self.voxel[a].isEnabled()]
        self.status.setText(
            ("Type the missing voxel size (" + ", ".join(missing) + "), then " if missing else "")
            + "check the stain table (a marker name for every channel used) and press Run.")

    # ---- 2. run --------------------------------------------------------

    def settings(self, input_file):
        method = self.method.currentData()
        voxel = tuple(self.voxel[a].value() if self.voxel[a].isEnabled() else None for a in "XYZ")
        return pipeline.RunSettings(
            input_file=input_file,
            output_dir=self._output_dir(),
            stain_rows=self.stain_table.rows(),
            roi=tuple(self.roi[k].value() for k in ("x0", "x1", "y0", "y1", "z0", "z1")),
            voxel_size=voxel,
            name_setup=self.name_setup.text().strip() or "experiment",
            use_setup=self.use_setup.isChecked(),
            nuclei_diameter=self.nuclei_diameter.value(),
            cell_diameter=self.cell_diameter.value(),
            trig_cellpose=method == "cellpose",
            trig_stardist=method == "stardist",
            trig_cellpose_cyto=self.cellpose_cyto.isChecked(),
            multilabel=self.multilabel.isChecked(),
            aggregate_distance_factor=self.aggregate.value(),
            pcm_thickness_factor=self.pcm.value(),
            export_vtk=self.export_vtk.isChecked(),
            export_stl=self.export_stl.isChecked(),
            export_fea=self.export_fea.isChecked(),
        )

    def run(self):
        self._guard(self._run)

    def _run(self):
        path = self._check_input()
        if self._file_read != path:
            raise UserError("Press Read file first (the stain table needs this file's channels).")
        errors, _ = self.stain_table.validate()
        if errors:
            raise UserError("Fix the stain table first:\n" + "\n".join(errors))
        s = self.settings(path)
        print(f"\n=== Run: {os.path.basename(path)} -> {s.output_dir} ===")

        self._clear_run_layers()
        self.progress.setValue(0)
        worker = create_worker(pipeline.run_pipeline, s, _start_thread=False)
        worker.yielded.connect(self._on_event)
        worker.errored.connect(self._on_error)
        worker.aborted.connect(lambda: self.status.setText("Stopped."))
        worker.finished.connect(lambda: self._set_busy(False))
        self._worker = worker
        self._set_busy(True, "Starting…")
        worker.start()

    def stop(self):
        if self._worker is not None:
            self._worker.quit()
            self.stop_button.setEnabled(False)
            self.status.setText(self.status.text() + "  (stopping after this step…)")

    # ---- events from the pipeline --------------------------------------

    def _on_event(self, event):
        try:
            if isinstance(event, pipeline.Step):
                self.progress.setValue(event.index - 1)
                self.status.setText(f"Step {event.index}/{event.total}: {event.title}…")
            elif isinstance(event, pipeline.Layer):
                self._add_layer(event)
            elif isinstance(event, pipeline.Finished):
                self.progress.setValue(self.progress.maximum())
                minutes, seconds = divmod(int(event.seconds), 60)
                self.status.setText(f"Done in {minutes} min {seconds} s: {event.n_cells} cells. "
                                    f"Results in {event.output_dir}")
                print(f"\nDone. Results in {event.output_dir}")
        except Exception as error:  # noqa: BLE001 - a display problem must not stop the run
            print(f"Could not show {getattr(event, 'name', event)}: {error}")

    def _add_layer(self, event):
        if event.name in self.viewer.layers:
            self.viewer.layers.remove(event.name)
        common = dict(name=event.name, scale=event.scale, visible=event.visible, blending="additive")
        if event.kind == "labels":
            layer = self.viewer.add_labels(event.data, **common)
        else:
            layer = self.viewer.add_image(event.data, colormap=event.colormap or "gray", **common)
        try:
            layer.units = ("um",) * len(event.scale)
        except Exception:
            pass  # older napari: no layer units
        first = not any(self._groups.values())
        self._groups.setdefault(event.group, []).append(layer)

        # Show the newest processing stage only; the earlier ones stay in the
        # layer list (tick their eye to compare).
        if event.group in IMAGE_STAGES and event.group != self._shown_stage:
            for group in IMAGE_STAGES:
                if group != event.group:
                    self._set_group_visible(group, False)
            self._shown_stage = event.group
        if event.group == "NUCLEI":
            self._set_group_visible("THRESHOLD", False)
        if first:
            self.viewer.scale_bar.visible = True
            self.viewer.reset_view()
        elif event.group in ("ZOOMED",) and len(self._groups["ZOOMED"]) == 1:
            self.viewer.reset_view()  # the resampled image has another voxel size

    def _set_group_visible(self, group, visible):
        for layer in self._groups.get(group, []):
            if layer in self.viewer.layers:
                layer.visible = visible

    def _clear_run_layers(self):
        for layers in self._groups.values():
            for layer in layers:
                if layer in self.viewer.layers:
                    self.viewer.layers.remove(layer)
        self._groups = {}
        self._shown_stage = None


class UserError(Exception):
    """An error the user can fix (shown without a traceback)."""


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def _smoke_test():
    """Run the whole pipeline on a small synthetic image (used to check a packaged build)."""
    import tempfile

    import numpy as np
    import tifffile
    from scipy import ndimage as ndi

    import napari_builtins  # noqa: F401  - napari's readers/writers
    for module in ("aicsimageio", "nd2", "readlif", "oiffile", "pyvista", "meshio", "tetgen",
                   "meshlib.mrmeshpy", "SimpleITK", "xlsxwriter", "reportlab.platypus", "cv2"):
        __import__(module)

    # Two channels: nuclei (bright spheres) and a cytoplasm stain around them.
    rng = np.random.default_rng(0)
    shape = (16, 128, 128)
    nuclei = np.zeros(shape, np.float32)
    cells = np.zeros(shape, np.float32)
    zz, yy, xx = np.indices(shape)
    for _ in range(12):
        z, y, x = rng.integers(5, 11), rng.integers(16, 112), rng.integers(16, 112)
        d2 = (zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2
        nuclei += d2 <= 4 ** 2
        cells += d2 <= 8 ** 2
    nuclei = ndi.gaussian_filter(np.clip(nuclei, 0, 1), 1) * 3000 + rng.normal(200, 20, shape)
    cells = ndi.gaussian_filter(np.clip(cells, 0, 1), 1.5) * 1500 + rng.normal(150, 20, shape)
    stack = np.stack([nuclei, cells], axis=1).clip(0, 65535).astype(np.uint16)  # Z, C, Y, X

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "smoke.tif")
        tifffile.imwrite(path, stack, imagej=True, resolution=(1 / 0.5, 1 / 0.5),
                         metadata={"spacing": 1.0, "unit": "um", "axes": "ZCYX"})
        info = pipeline.read_file_info(path)
        assert len(info["channels"]) == 2, info
        rows = nh._default_stain_rows(info["channels"])
        rows[0].update(marker="DAPI")
        rows[2].update(marker="ACTIN", intracellular=True)
        s = pipeline.RunSettings(input_file=path, output_dir=os.path.join(folder, "out"),
                                 stain_rows=rows, voxel_size=(0.5, 0.5, 1.0),
                                 nuclei_diameter=4.0, cell_diameter=8.0, use_setup=False)
        events = list(pipeline.run_pipeline(s))
        done = events[-1]
        assert isinstance(done, pipeline.Finished), done
        n_layers = sum(isinstance(e, pipeline.Layer) for e in events)
        outputs = sorted(os.listdir(done.output_dir))
        print(f"Smoke run: {done.n_cells} cells, {n_layers} layers, outputs {outputs}")
        assert any(name.endswith("_segmentation.xlsx") for name in outputs), outputs
    print(f"{APP_NAME} {APP_VERSION} smoke test OK (napari {napari.__version__}).")


def main():
    # A windowed (no console) build has no stdout/stderr; some libraries write to them.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w"))

    if "--smoke-test" in sys.argv:
        # Never let a windowed build show an error dialog here: write the log and exit.
        try:
            _smoke_test()
            status, report = 0, "OK\n"
        except BaseException:  # noqa: BLE001
            status, report = 1, traceback.format_exc()
        with open("smoke_test.log", "w", encoding="utf-8") as file:
            file.write(report)
        print(report)
        sys.exit(status)

    viewer = napari.Viewer(title=f"{APP_NAME} {APP_VERSION}")
    panel = SegmentationPanel(viewer)
    out, err = LogStream(sys.stdout), LogStream(sys.stderr)
    out.text_written.connect(panel.append_log, Qt.QueuedConnection)
    err.text_written.connect(panel.append_log, Qt.QueuedConnection)
    sys.stdout, sys.stderr = out, err
    viewer.window.add_dock_widget(panel, name=APP_NAME, area="right")
    print(f"{APP_NAME} {APP_VERSION} (napari {napari.__version__}).\n"
          "Choose an image, press Read file, check the stain table, then press Run.")
    napari.run()


if __name__ == "__main__":
    main()
