"""NucleoSeg3D desktop app: the notebook pipelines in one napari window.

A settings panel is docked on the right of napari:

1. **Analysis**: nuclei segmentation (NucleoSeg3D v1.6.43) or LIVE/DEAD
   (NucleoSeg3D LD v1.2.3), and the validated settings version (the
   best-scoring one is marked and chosen by default). The rest of the panel
   follows the analysis chosen.
2. **Image**: choose the image (LIVE/DEAD: optionally a separate DEAD image)
   and press **Read file**: the channels, the voxel size and the image size
   are read; the ROI is set to the whole image. Tick *Draw the ROI* to see
   the image in napari and drag the yellow rectangle.
3. **Stain table**: filled in from the channels (or loaded from the saved
   table of the experiment).
4. **Segmentation**: sizes, method, which processing steps run, the
   settings of the analysis.
5. **Run**: the pipeline runs in the background and every step appears in
   napari as soon as it is done; the outputs are written to the output folder.

The processing is done by ``app/pipeline.py``, which calls the same helpers
(``helpers/``) as the notebooks.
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

import numpy as np  # noqa: E402
import napari  # noqa: E402
from napari.qt.threading import create_worker  # noqa: E402
from qtpy.QtCore import QObject, Qt, Signal  # noqa: E402
from qtpy.QtGui import QTextCursor  # noqa: E402
from qtpy.QtWidgets import (  # noqa: E402
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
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
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app import pipeline, updates  # noqa: E402
from helpers import notebook_helpers as nh  # noqa: E402

APP_NAME = "NucleoSeg3D"
APP_VERSION = "1.6.43"

IMAGE_FILTER = ("Microscopy images (" + " ".join(f"*{e}" for e in nh.SUPPORTED_IMAGE_EXTENSIONS)
                + ");;All files (*)")
DEFAULT_OUTPUT_NAME = "NucleoSeg3D_output"

# Layer groups of the processing stages: only the latest one is shown.
IMAGE_STAGES = ("ORIGINAL", "NORMALIZED", "ZOOMED", "DENOISED", "CORRECTED", "FILTERED", "EQ")

MODE_LABELS = {
    "nuclei": "Nuclei segmentation",
    "ld": "LIVE/DEAD",
}
MODE_DESCRIPTIONS = {
    "nuclei": "<i>NucleoSeg3D v1.6.43: nuclei, cell bodies, pericellular matrix, "
              "marker-positive cells and aggregates.</i>",
    "ld": "<i>NucleoSeg3D LD v1.2.3: nuclei from the nuclear markers, cell bodies from "
          "the cytoplasmic markers, and a LIVE / DEAD call for every cell. Cell diameter: "
          "the XY diameter of a cell body as it looks in the image (validated: 10 µm, "
          "calcein at 10x).</i>",
}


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


def _set_row_visible(form, field, visible):
    """Show / hide one row of a QFormLayout (label and field)."""
    field.setVisible(visible)
    label = form.labelForField(field)
    if label is not None:
        label.setVisible(visible)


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
# Stain tables (the Qt versions of the notebooks' Cell 5 tables)
# --------------------------------------------------------------------------

class StainTable(QWidget):
    """Base stain table: one row per condition with its name, marker, channel
    and colour, plus the columns of the analysis (subclasses). Fixed rows
    (e.g. NUCLEI, LIVE) can't be renamed or removed."""

    COLUMNS = ("Condition", "Marker", "Channel", "Color")
    FIXED = ()
    MARKER_HINTS = {}
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.channels = []
        self._load_notes = []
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

        buttons = QHBoxLayout()
        for label, tooltip, callback in self.buttons():
            button = QPushButton(label)
            button.setToolTip(tooltip)
            button.clicked.connect(callback)
            buttons.addWidget(button)
        remove = QPushButton("Remove")
        remove.setToolTip("Remove the selected stain")
        remove.clicked.connect(self._remove_selected)
        buttons.addWidget(remove)
        buttons.addStretch(1)
        self.status = QLabel()
        self.status.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        layout.addWidget(self.status)
        self.changed.connect(self._update_status)
        self._update_status()

    # ---- to define in the subclasses -------------------------------------

    def buttons(self):
        return []

    def default_rows(self, channels):
        raise NotImplementedError

    def load_saved(self, path, channels):
        raise NotImplementedError

    def _validate_rows(self, rows, channels, notes):
        raise NotImplementedError

    def _add_extra_cells(self, r, row, fixed):
        pass

    def _extra_values(self, r, fixed):
        return {}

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

    def _add_row(self, row, emit=True):
        fixed = row["condition"] in self.FIXED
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
        marker = QTableWidgetItem(row.get("marker", ""))
        marker.setToolTip(self.MARKER_HINTS.get(row["condition"], "Marker name"))
        self.table.setItem(r, 1, marker)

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

        self._add_extra_cells(r, row, fixed)
        self.table.blockSignals(False)
        if emit:
            self.changed.emit()

    def _remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            if self.table.item(r, 0).text() in self.FIXED:
                continue  # fixed rows stay (set their channel to 'no')
            self.table.removeRow(r)
        self.changed.emit()

    def _item_changed(self, item):
        self._load_notes = []
        self.changed.emit()

    def rows(self):
        out = []
        for r in range(self.table.rowCount()):
            condition = self.table.item(r, 0).text().strip().upper()
            fixed = condition in self.FIXED
            out.append(dict(
                condition=condition,
                marker=(self.table.item(r, 1).text() if self.table.item(r, 1) else "").strip(),
                channel=self.table.cellWidget(r, 2).currentText(),
                color=self.table.cellWidget(r, 3).currentText(),
                **self._extra_values(r, fixed),
            ))
        return out

    def display_names(self):
        """``{channel: (layer name, colour)}`` of the used channels (for the ROI preview)."""
        return {r["channel"]: (f"{r['condition']} ({r['marker']})" if r["marker"]
                               else r["condition"], r["color"])
                for r in self.rows() if r["channel"] != nh._STAIN_NO_CHANNEL}

    # ---- checks -------------------------------------------------------

    def validate(self):
        if not self.table.rowCount():
            return ["Read a file first (the stain table needs its channels)."], []
        return self._validate_rows(self.rows(), self.channels, self._load_notes)

    def _update_status(self):
        errors, notes = self.validate()
        if errors:
            text = "<span style='color:#e06c5a'><b>To fix:</b></span><br>" + "<br>".join(errors)
        else:
            text = "<span style='color:#5bb974'><b>Stain table OK.</b></span>"
        if notes:
            text += "<br><i>" + "<br>".join(notes) + "</i>"
        self.status.setText(text)


class NucleiStainTable(StainTable):
    """Nuclei segmentation: NUCLEI and CYTOPLASM fixed rows, intracellular /
    membrane ticks (checked as ``helpers.validate_stain_rows``)."""

    COLUMNS = ("Condition", "Marker", "Channel", "Color", "Intracellular", "Membrane")
    FIXED = tuple(nh._STAIN_FIXED_CONDITIONS)

    def buttons(self):
        return [("Add stain", "Another stain (STAIN_<n>)", lambda: self._add_row(self._new_row()))]

    def default_rows(self, channels):
        return nh._default_stain_rows(channels)

    def load_saved(self, path, channels):
        return nh.load_saved_stain_rows(path, channels)

    def _validate_rows(self, rows, channels, notes):
        return nh.validate_stain_rows(rows, channels, notes)

    def _new_row(self):
        taken = {r["condition"] for r in self.rows()}
        n = 1
        while f"STAIN_{n}" in taken:
            n += 1
        return dict(condition=f"STAIN_{n}", marker="", channel=nh._STAIN_NO_CHANNEL,
                    color=nh.STAIN_COLORS[n % len(nh.STAIN_COLORS)], intracellular=False,
                    membrane=False)

    def _add_extra_cells(self, r, row, fixed):
        membrane = bool(row.get("membrane")) and not fixed
        for col, checked in ((4, bool(row.get("intracellular")) and not fixed and not membrane),
                             (5, membrane)):
            item = QTableWidgetItem()
            # NUCLEI / CYTOPLASM: no tick (greyed out)
            item.setFlags(Qt.NoItemFlags if fixed else (Qt.ItemIsUserCheckable | Qt.ItemIsEnabled))
            item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            self.table.setItem(r, col, item)

    def _extra_values(self, r, fixed):
        return dict(
            intracellular=not fixed and self.table.item(r, 4).checkState() == Qt.Checked,
            membrane=not fixed and self.table.item(r, 5).checkState() == Qt.Checked,
        )

    def _item_changed(self, item):
        # A marker is either intracellular or membrane, not both.
        if item.column() in (4, 5) and item.checkState() == Qt.Checked:
            other = self.table.item(item.row(), 9 - item.column())
            if other is not None and other.checkState() == Qt.Checked:
                self.table.blockSignals(True)
                other.setCheckState(Qt.Unchecked)
                self.table.blockSignals(False)
        super()._item_changed(item)


class LDStainTable(StainTable):
    """LIVE/DEAD: LIVE and DEAD fixed rows, each marker nuclear or cytoplasmic
    (checked as ``helpers.validate_ld_stain_rows``)."""

    COLUMNS = ("Condition", "Marker", "Channel", "Color", "Localization")
    FIXED = tuple(nh._LD_FIXED_CONDITIONS)
    MARKER_HINTS = {"LIVE": "e.g. CALCEIN", "DEAD": "e.g. ETHD-1"}
    LOCALIZATIONS = (("Nuclear", "nuclear"), ("Cytoplasmic", "cytoplasmic"))

    def buttons(self):
        return [
            ("Add LIVE stain", "Another LIVE marker (LIVE_2, ...), e.g. Hoechst: a cell positive "
                               "for it only is LIVE, with a DEAD marker too it is DEAD",
             lambda: self._add_row(nh.new_ld_stain_row(self.rows(), self.channels, "LIVE"))),
            ("Add DEAD stain", "Another DEAD marker (DEAD_2, ...)",
             lambda: self._add_row(nh.new_ld_stain_row(self.rows(), self.channels, "DEAD"))),
            ("Add other stain", "Segmented and quantified, not in the LIVE/DEAD call",
             lambda: self._add_row(nh.new_ld_stain_row(self.rows(), self.channels))),
        ]

    def default_rows(self, channels):
        return nh._default_ld_stain_rows(channels)

    def load_saved(self, path, channels):
        return nh.load_saved_ld_stain_rows(path, channels)

    def _validate_rows(self, rows, channels, notes):
        return nh.validate_ld_stain_rows(rows, channels, notes)

    def _add_extra_cells(self, r, row, fixed):
        combo = QComboBox()
        for label, value in self.LOCALIZATIONS:
            combo.addItem(label, value)
        value = row.get("localization")
        combo.setCurrentIndex(1 if value == "cytoplasmic" else 0)
        combo.setToolTip("Nuclear: stains the nucleus (e.g. EthD-1, PI, Hoechst). "
                         "Cytoplasmic: stains the cell body (e.g. calcein).")
        combo.currentIndexChanged.connect(lambda _: self.changed.emit())
        self.table.setCellWidget(r, 4, combo)

    def _extra_values(self, r, fixed):
        return dict(localization=self.table.cellWidget(r, 4).currentData())


# --------------------------------------------------------------------------
# Results window
# --------------------------------------------------------------------------

def _format_value(value):
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "–"
        return f"{value:.0f}" if float(value).is_integer() and abs(value) >= 100 else f"{value:.2f}"
    if isinstance(value, (dict, list, tuple)):
        return ", ".join(f"{k}: {v}" for k, v in value.items()) if isinstance(value, dict) \
            else ", ".join(map(str, value))
    return str(value)


class ResultsWindow(QWidget):
    """A quick look at the results, filled in while the run goes on
    (`pipeline.Result` events): one section per kind of result, as a
    two-column list (``values``) or a table (``table``)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.Window)
        self.setWindowTitle(f"{APP_NAME} - Results")
        self.resize(620, 680)
        self._sections = {}  # title -> {"box", "table", "values"}

        self.title = QLabel("No run yet.")
        self.title.setWordWrap(True)
        copy = QPushButton("Copy all")
        copy.setToolTip("Copy every table, tab-separated (paste into Excel).")
        copy.clicked.connect(self._copy_all)
        top = QHBoxLayout()
        top.addWidget(self.title, 1)
        top.addWidget(copy)

        content = QWidget()
        self._layout = QVBoxLayout(content)
        self._layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(scroll)

    def clear(self, title):
        for section in self._sections.values():
            section["box"].deleteLater()
        self._sections = {}
        self.title.setText(title)

    def add(self, result):
        section = self._section(result.section)
        if result.table is not None:
            df = result.table
            section["values"] = None
            headers = [df.index.name or ""] + [str(c) for c in df.columns]
            rows = [[str(index)] + [_format_value(v) for v in row]
                    for index, row in zip(df.index, df.itertuples(index=False))]
        else:
            if section["values"] is None:
                section["values"] = {}
            section["values"].update(result.values or {})
            headers = ["", ""]
            rows = [[str(k), _format_value(v)] for k, v in section["values"].items()]
        self._fill(section["table"], headers, rows)

    def _section(self, title):
        if title not in self._sections:
            box = QGroupBox(title)
            table = QTableWidget()
            table.setEditTriggers(QAbstractItemView.NoEditTriggers)
            table.verticalHeader().setVisible(False)
            table.setSelectionMode(QAbstractItemView.ExtendedSelection)
            QVBoxLayout(box).addWidget(table)
            self._layout.insertWidget(self._layout.count() - 1, box)  # before the stretch
            self._sections[title] = {"box": box, "table": table, "values": None}
        return self._sections[title]

    @staticmethod
    def _fill(table, headers, rows):
        table.clear()
        table.setColumnCount(len(headers))
        table.setRowCount(len(rows))
        two_columns = headers == ["", ""]
        table.horizontalHeader().setVisible(not two_columns)
        table.setHorizontalHeaderLabels(headers)
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                item = QTableWidgetItem(text)
                if two_columns and c == 0:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                table.setItem(r, c, item)
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        # show every row (the window scrolls, not each table)
        height = table.horizontalHeader().height() if not two_columns else 0
        height += sum(table.rowHeight(r) for r in range(table.rowCount()))
        table.setFixedHeight(height + 2 * table.frameWidth() + 4)

    def _copy_all(self):
        import re

        from qtpy.QtWidgets import QApplication

        title = re.sub(r"<br\s*/?>", "\n", self.title.text())
        lines = [re.sub(r"<[^>]+>", "", title), ""]
        for title, section in self._sections.items():
            table = section["table"]
            lines.append(title)
            if table.horizontalHeader().isVisible():
                lines.append("\t".join(table.horizontalHeaderItem(c).text()
                                       for c in range(table.columnCount())))
            for r in range(table.rowCount()):
                lines.append("\t".join(table.item(r, c).text() if table.item(r, c) else ""
                                       for c in range(table.columnCount())))
            lines.append("")
        QApplication.clipboard().setText("\n".join(lines))


# --------------------------------------------------------------------------
# Hand-set contrast
# --------------------------------------------------------------------------

class ContrastDialog(QDialog):
    """Small window shown while the run waits for the contrast / gamma: the
    channels are napari layers ('Contrast ...'), adjusted with napari's own
    layer controls; this window shows their values and confirms them.
    Closing it confirms too (as closing the notebook's setup viewer)."""

    def __init__(self, panel, request, layers):
        super().__init__(panel)
        self.setWindowTitle("Contrast and gamma")
        self.setWindowFlags(Qt.Tool)  # stays above the napari window, no taskbar entry
        self.setModal(False)
        self._panel, self._request, self._layers = panel, request, layers
        self._done = False

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Select a <b>Contrast …</b> layer in the napari layer list and set its "
            "<b>contrast limits</b> and <b>gamma</b> in the layer controls (top left). "
            "Each channel starts at its suggested value. Press <b>Confirm and continue</b> "
            "when every channel looks right.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        if request.note:
            note = QLabel(f"<i>{request.note}</i>")
            note.setWordWrap(True)
            layout.addWidget(note)

        grid = QGridLayout()
        for col, title in enumerate(("Channel", "Contrast min – max", "Gamma")):
            grid.addWidget(QLabel(f"<b>{title}</b>"), 0, col)
        self._value_labels = []
        for row, (channel, layer) in enumerate(zip(request.channels, layers), start=1):
            select = QPushButton(f"{channel['condition']} ({channel['marker']})")
            select.setFlat(True)
            select.setToolTip("Select this layer in napari")
            select.clicked.connect(lambda _=False, l=layer: self._select(l))
            limits, gamma = QLabel(), QLabel()
            grid.addWidget(select, row, 0)
            grid.addWidget(limits, row, 1)
            grid.addWidget(gamma, row, 2)
            self._value_labels.append((limits, gamma))
            layer.events.contrast_limits.connect(self._refresh)
            layer.events.gamma.connect(self._refresh)
        layout.addLayout(grid)

        buttons = QHBoxLayout()
        reset = QPushButton("Reset to suggested")
        reset.clicked.connect(self._reset)
        confirm = QPushButton("Confirm and continue")
        confirm.setDefault(True)
        confirm.clicked.connect(self.confirm)
        buttons.addWidget(reset)
        buttons.addStretch(1)
        buttons.addWidget(confirm)
        layout.addLayout(buttons)
        self._refresh()
        if layers:
            self._select(layers[0])

    def _select(self, layer):
        viewer = self._panel.viewer
        if layer in viewer.layers:
            viewer.layers.selection.active = layer

    def _refresh(self, event=None):
        for layer, (limits, gamma) in zip(self._layers, self._value_labels):
            lo, hi = layer.contrast_limits
            limits.setText(f"{lo:.0f} – {hi:.0f}")
            gamma.setText(f"{layer.gamma:.2f}")

    def _reset(self):
        for channel, layer in zip(self._request.channels, self._layers):
            layer.contrast_limits = (channel["cont_min"], channel["cont_max"])
            layer.gamma = channel["gamma"]

    def confirm(self):
        values = {channel["condition"]: (*layer.contrast_limits, layer.gamma)
                  for channel, layer in zip(self._request.channels, self._layers)}
        self._finish(values)

    def cancel(self):
        self._finish(None)

    def _finish(self, values):
        if self._done:
            return
        self._done = True
        for layer in self._layers:
            try:
                layer.events.contrast_limits.disconnect(self._refresh)
                layer.events.gamma.disconnect(self._refresh)
            except Exception:
                pass
        if values is None:
            self._request.cancel()
        else:
            self._request.answer(values)
        self._panel._contrast_closed(self._layers, confirmed=values is not None)
        self.close()

    def closeEvent(self, event):
        if not self._done:
            self.confirm()
        event.accept()


# --------------------------------------------------------------------------
# The panel
# --------------------------------------------------------------------------

class SegmentationPanel(QWidget):
    """Settings, Read file / Run, progress and log, docked in the napari window."""

    def __init__(self, viewer: napari.Viewer):
        super().__init__()
        self.viewer = viewer
        self._worker = None
        self._preview_worker = None
        self._file_info = None
        self._file_key = None           # (image, DEAD image) the file info belongs to
        self._groups = {}               # layer group -> [layers] of the current run
        self._shown_stage = None
        self._preview_layers = []       # the whole image, for drawing the ROI
        self._roi_layer = None          # the yellow ROI rectangle
        self._syncing_roi = False
        self._contrast_dialog = None    # open while the run waits for the contrast
        self.results = ResultsWindow(self)
        self._build_ui()
        self._on_mode_changed()

    # ---- UI ------------------------------------------------------------

    def _build_ui(self):
        content = QWidget()
        layout = QVBoxLayout(content)

        # New version of the app (shown by show_update)
        self.update_notice = QLabel()
        self.update_notice.setWordWrap(True)
        self.update_notice.setOpenExternalLinks(True)
        self.update_notice.setTextFormat(Qt.RichText)
        self.update_notice.setStyleSheet(
            "QLabel { border: 1px solid #e0a030; border-radius: 4px; padding: 6px; }")
        self.update_notice.setVisible(False)
        layout.addWidget(self.update_notice)

        # 1. Analysis
        analysis = QGroupBox("1. Analysis")
        form = QFormLayout(analysis)
        self.mode_buttons = QButtonGroup(self)
        mode_row = QHBoxLayout()
        self.mode_radio = {}
        for mode in pipeline.MODES:
            radio = QRadioButton(MODE_LABELS[mode])
            self.mode_radio[mode] = radio
            self.mode_buttons.addButton(radio)
            mode_row.addWidget(radio)
        mode_row.addStretch(1)
        self.mode_radio["nuclei"].setChecked(True)
        self.mode_buttons.buttonToggled.connect(lambda *_: self._on_mode_changed())
        self.mode_description = QLabel()
        self.mode_description.setWordWrap(True)
        self.settings_version = QComboBox()
        self.settings_version.setToolTip(
            "Validated segmentation settings: the app's own and the ones added to the settings "
            "folder. Nuclei segmentation: optimal_settings_v<version>.json, ★ = the best nuclei "
            "scores on the manual ground truths. LIVE/DEAD: optimal_settings_ld_v<version>.json, "
            "★ = the newest (validated on a LIVE/DEAD ground truth).")
        self.settings_version.currentIndexChanged.connect(self._on_settings_changed)
        reload_settings = QToolButton()
        reload_settings.setText("↻")
        reload_settings.setToolTip("Look for new settings files in the settings folder.")
        reload_settings.clicked.connect(self._fill_settings_versions)
        open_folder = QToolButton()
        open_folder.setText("Folder")
        open_folder.setToolTip(
            "Open the settings folder: a settings file (optimal_settings_v<version>.json or "
            "optimal_settings_ld_v<version>.json) copied there is listed here without updating "
            f"the app.\n{pipeline.user_settings_dir()}")
        open_folder.clicked.connect(self._open_settings_folder)
        settings_row = QHBoxLayout()
        settings_row.addWidget(self.settings_version, 1)
        settings_row.addWidget(reload_settings)
        settings_row.addWidget(open_folder)
        # filled by _on_mode_changed, once the whole panel exists
        form.addRow(mode_row)
        form.addRow(self.mode_description)
        form.addRow("Settings", settings_row)
        layout.addWidget(analysis)

        # 2. Image
        files = QGroupBox("2. Image")
        self.files_form = form = QFormLayout(files)
        self.input_path = PathField("microscopy image (.nd2, .tif, .czi, .lif, .oib)",
                                    tooltip="The image to analyse (LIVE/DEAD: the stacked image, "
                                            "or the LIVE image if DEAD is a separate file).")
        self.dead_path = PathField("leave empty for a multichannel image; only for a "
                                   "separate DEAD file",
                                   tooltip="LIVE/DEAD with separate images: the DEAD image (same "
                                           "size and voxel size as the LIVE image). Leave empty "
                                           "for a stacked image.")
        self.output_path = PathField(f"<image folder>/{DEFAULT_OUTPUT_NAME}", kind="folder",
                                     tooltip="Where the results, the stain table and the "
                                             "contrast setup are saved.")
        self.read_button = QPushButton("Read file")
        self.read_button.setToolTip("Read the channels, the voxel size and the image size "
                                    "(not the pixels).")
        self.read_button.clicked.connect(self.read_file)
        self.file_info = QLabel("No file read yet.")
        self.file_info.setWordWrap(True)
        form.addRow("Image", self.input_path)
        form.addRow("DEAD image", self.dead_path)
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
            self.roi[name] = _int(0, 0, 1_000_000,
                                  tooltip="Region of interest in pixels / slices (start "
                                          "included, end excluded). Read file sets it to the "
                                          "whole image.")
            self.roi[name].valueChanged.connect(self._roi_typed)
        for row, axis in enumerate("xyz"):
            grid.addWidget(QLabel(f"ROI {axis}"), 1 + row, 0)
            grid.addWidget(self.roi[f"{axis}0"], 1 + row, 1, 1, 2)
            grid.addWidget(QLabel("to"), 1 + row, 3)
            grid.addWidget(self.roi[f"{axis}1"], 1 + row, 4, 1, 2)
        self.draw_roi = QCheckBox("Draw the ROI on the image in napari")
        self.draw_roi.setToolTip("Shows the whole image with a yellow rectangle: drag its "
                                 "corners / edges to set the X and Y range (Z: type it above).")
        self.draw_roi.toggled.connect(self._on_draw_roi_toggled)
        full = QPushButton("Whole image")
        full.setToolTip("Reset the ROI to the whole image.")
        full.clicked.connect(self._reset_roi)
        grid.addWidget(self.draw_roi, 4, 0, 1, 4)
        grid.addWidget(full, 4, 4, 1, 2)
        layout.addWidget(geometry)

        # 3. Stain table
        stains = QGroupBox("3. Stain table")
        stains_layout = QVBoxLayout(stains)
        setup = QFormLayout()
        self.name_setup = QLineEdit("experiment")
        self.name_setup.setToolTip("Prefix of the stain table and contrast setup files "
                                   "(<name>_stain_dict.json / <name>_ld_stain_dict.json, "
                                   "<name>_setup.csv).")
        self.use_setup = QCheckBox("Reuse the saved stain table and contrast")
        self.use_setup.setChecked(True)
        self.manual_contrast = QCheckBox("Set the contrast and gamma by hand")
        self.manual_contrast.setToolTip(
            "The run pauses after the contrast step: every channel is shown in napari at its "
            "suggested (calibrated or saved) contrast and gamma; adjust them with napari's layer "
            "controls, then press Confirm. The values are saved in <name>_setup.csv.")
        setup.addRow("Experiment name", self.name_setup)
        setup.addRow(self.use_setup)
        setup.addRow(self.manual_contrast)
        stains_layout.addLayout(setup)
        self.stain_tables = {"nuclei": NucleiStainTable(), "ld": LDStainTable()}
        self.stain_stack = QStackedWidget()
        for mode in pipeline.MODES:
            self.stain_stack.addWidget(self.stain_tables[mode])
        stains_layout.addWidget(self.stain_stack)
        self.stain_hint = QLabel()
        self.stain_hint.setWordWrap(True)
        stains_layout.addWidget(self.stain_hint)
        layout.addWidget(stains)

        # 4. Segmentation
        seg = QGroupBox("4. Segmentation")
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

        # Processing steps (Cells 9-14)
        steps = QGroupBox("Processing steps")
        steps_layout = QGridLayout(steps)
        self.step_boxes = {}
        for i, (key, label) in enumerate(pipeline.PROCESSING_STEPS.items()):
            box = QCheckBox(label)
            box.setChecked(True)
            box.setToolTip("Untick to skip: its input is passed on unchanged to the next step.")
            box.toggled.connect(self._update_steps_note)
            self.step_boxes[key] = box
            steps_layout.addWidget(box, i // 2, i % 2)
        self.depth_correction = QCheckBox("Depth correction (signal lost with depth)")
        self.depth_correction.setToolTip(
            "Before Normalize: measure how the signal fades with depth (Z) and compensate it "
            "(nuclei channel / nuclear markers, exponential model). Off in the validated "
            "settings. Needs Normalize and a 3D image (more than 2 slices).")
        self.depth_correction.toggled.connect(self._update_steps_note)
        self.step_boxes["normalize"].toggled.connect(self.depth_correction.setEnabled)
        steps_layout.addWidget(self.depth_correction, 3, 0, 1, 2)
        self.steps_note = QLabel()
        self.steps_note.setWordWrap(True)
        steps_layout.addWidget(self.steps_note, 4, 0, 1, 2)
        layout.addWidget(steps)
        self._update_steps_note()

        # Nuclei mode: opt-in settings (v1.6.42, v1.6.43; off in the validated settings)
        self.opt_in_group = QGroupBox("Opt-in options (not validated)")
        opt_layout = QVBoxLayout(self.opt_in_group)
        tips = {
            "nuclei_depth_window":
                "Deep stacks whose NUCLEI signal-to-noise drops with depth: a contrast window "
                "per depth, applied only when the stack passes its depth / SNR test (see the "
                "log and the Results window), with a side-view recovery of missed nuclei. "
                "Needs settings v1.6.42 or later.",
            "nuclei_drop_truncated":
                "Remove the nuclei cut by the image border with less than half of them inside.",
            "nuclei_second_pass_gamma":
                "High-background NUCLEI channel (signal-to-noise < 20, flagged in the Results "
                "window): add the dim nuclei a second pass at gamma 1.0 finds where none was "
                "found. Also adds some false detections: check the nuclei in napari.",
            "cyto_membrane_weight":
                "Cell bodies: a bright membrane stain (a stain ticked Membrane) marks the "
                "border between touching cells. Helps where the membrane stain is a thin ring "
                "around each cell; lowers the cell bodies where it fills the cells.",
        }
        self.opt_in_boxes = {}
        for key, label in pipeline.OPT_IN_LABELS.items():
            box = QCheckBox(label)
            box.setToolTip(tips[key])
            self.opt_in_boxes[key] = box
            opt_layout.addWidget(box)
        layout.addWidget(self.opt_in_group)

        # Nuclei mode: compartments
        self.compartments = QGroupBox("Cell compartments")
        form = QFormLayout(self.compartments)
        self.aggregate = _double(0.05, 0.0, 10.0, decimals=3, step=0.01, suffix="× cell diam.",
                                 tooltip="Cells closer than this form one aggregate.")
        self.pcm = _double(0.05, 0.0, 10.0, decimals=3, step=0.01, suffix="× cell diam.",
                           tooltip="Thickness of the pericellular matrix shell.")
        form.addRow("Aggregate distance", self.aggregate)
        form.addRow("PCM thickness", self.pcm)
        layout.addWidget(self.compartments)

        # LIVE/DEAD mode: bright signal and call
        self.ld_group = QGroupBox("LIVE/DEAD call")
        form = QFormLayout(self.ld_group)
        self.ld_filter_by_hand = QCheckBox("Set the bright-signal filter by hand")
        self.ld_filter_by_hand.setToolTip(
            "Off: the validated filter of the LIVE/DEAD settings (LD v1.2.3: one value per "
            "localization, every cell judged at its own depth). On: the three values below, "
            "for every marker. LD v1.2.2 settings have no filter: the values below are used.")
        self.ld_filter_by_hand.toggled.connect(self._update_ld_filter)
        self.ld_min_brightness = _double(
            0.3, 0.0, 1.0, decimals=2, step=0.05, suffix="× bright cell",
            tooltip="LIVE/DEAD objects dimmer than this × the typical bright cell (above "
                    "background) are discarded (0 = off).")
        self.ld_edge_brightness = _double(
            0.15, 0.0, 1.0, decimals=2, step=0.05, suffix="× bright cell",
            tooltip="LIVE/DEAD voxels dimmer than this × the typical bright cell are "
                    "background (0 = off).")
        self.ld_min_snr = _double(
            5.0, 0.0, 100.0, decimals=1, step=0.5, suffix="× noise",
            tooltip="An object must also stand at least this × the noise above the "
                    "background (0 = off).")
        self.min_positive_fraction = _double(
            0.2, 0.0, 1.0, decimals=2, step=0.05,
            tooltip="A cell is positive for a marker when the marker covers at least this "
                    "fraction of its compartment (nucleus or whole cell).")
        self.ld_rule = QComboBox()
        self.ld_rule.addItem("DEAD wins (dead_priority)", "dead_priority")
        self.ld_rule.addItem("Higher coverage wins (coverage)", "coverage")
        self.ld_rule.setToolTip("dead_priority: DEAD-positive -> DEAD, LIVE-positive only -> "
                                "LIVE. coverage: the marker covering more of the cell wins.")
        form.addRow(self.ld_filter_by_hand)
        form.addRow("Min brightness", self.ld_min_brightness)
        form.addRow("Edge brightness", self.ld_edge_brightness)
        form.addRow("Min signal / noise", self.ld_min_snr)
        form.addRow("Min positive fraction", self.min_positive_fraction)
        form.addRow("Rule", self.ld_rule)
        layout.addWidget(self.ld_group)

        # Quantification and exports
        quant = QGroupBox("Quantification and exports")
        form = QFormLayout(quant)
        self.multilabel = QCheckBox("Multi-marker combinations in the summary")
        self.multilabel.setChecked(True)
        self.export_vtk = QCheckBox("VTK volumes (ParaView, slow)")
        self.export_stl = QCheckBox("STL mesh per marker (slow)")
        self.export_fea = QCheckBox("FEA mesh, Abaqus .inp (slow)")
        form.addRow(self.multilabel)
        form.addRow(self.export_vtk)
        form.addRow(self.export_stl)
        form.addRow(self.export_fea)
        layout.addWidget(quant)

        # 5. Run
        run = QGroupBox("5. Run")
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
        self.results_button = QPushButton("Results")
        self.results_button.setMinimumHeight(32)
        self.results_button.setToolTip("Show the results window (filled in during the run).")
        self.results_button.clicked.connect(self._show_results)
        buttons.addWidget(self.run_button, 3)
        buttons.addWidget(self.stop_button, 1)
        buttons.addWidget(self.results_button, 1)
        run_layout.addLayout(buttons)
        self.progress = QProgressBar()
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
        self.setMinimumWidth(480)

    def _fill_settings_versions(self):
        mode = self.mode()
        previous = self.settings_version.currentData()
        try:
            versions = pipeline.settings_versions(mode)
        except Exception as error:  # noqa: BLE001 - the run still works with 'best'
            print(f"Could not list the settings files: {error}")
            versions = []
        self.settings_version.blockSignals(True)
        self.settings_version.clear()
        if not versions:
            self.settings_version.addItem("best", {"version": "best", "path": None,
                                                   "mode": mode})
        for i, v in enumerate(versions):
            v = dict(v, mode=mode)
            label = (("LD " if mode == "ld" else "") + f"v{v['version']}"
                     + (" ★" if v["best"] else "")
                     + (" [added]" if v["source"] == "added" else ""))
            self.settings_version.addItem(label, v)
            if mode == "ld":
                tip = (("Newest LIVE/DEAD settings. " if v["best"] else "")
                       + (f"Nuclei settings v{v['nuclei_version']}. " if v["path"] else "")
                       + v["summary"] + (f"\n{v['path']}" if v["path"] else ""))
            else:
                tip = (("Best: " if v["best"] else "")
                       + f"nuclei mean F1 {v['mean_f1']:.2f}, F1@0.5 {v['f1_50']:.2f} on "
                         f"{v['n_ground_truths']} manual ground truths\n{v['path']}")
            self.settings_version.setItemData(i, tip, Qt.ToolTipRole)
        # The best one is listed first and chosen; a version picked by hand
        # (not the best) stays chosen when the list is reloaded.
        index = 0
        if previous and previous.get("mode") == mode and not previous.get("best"):
            index = next((i for i, v in enumerate(versions)
                          if v["version"] == previous.get("version")), 0)
        self.settings_version.setCurrentIndex(index)
        self.settings_version.blockSignals(False)
        self._on_settings_changed()

    def _on_settings_changed(self, *_):
        """The options that depend on the settings chosen."""
        data = self.settings_version.currentData() or {}
        options = set(data.get("options", ())) | set(pipeline.OPT_IN_EVERY_VERSION)
        for key, box in self.opt_in_boxes.items():
            box.setEnabled(key in options)
            if key not in options:
                box.setChecked(False)
        # LD v1.2.2 settings have no bright-signal filter: the panel's values
        has_filter = bool(data.get("ld_filter", True))
        self.ld_filter_by_hand.setEnabled(has_filter)
        if not has_filter:
            self.ld_filter_by_hand.setChecked(True)
        elif getattr(self, "_ld_filter_forced", False):
            self.ld_filter_by_hand.setChecked(False)  # back to the validated filter
        self._ld_filter_forced = not has_filter
        self._update_ld_filter()

    def _update_ld_filter(self, *_):
        on = self.ld_filter_by_hand.isChecked()
        for box in (self.ld_min_brightness, self.ld_edge_brightness, self.ld_min_snr):
            box.setEnabled(on)

    def _open_settings_folder(self):
        from qtpy.QtCore import QUrl
        from qtpy.QtGui import QDesktopServices

        folder = pipeline.user_settings_dir()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            self._on_error(UserError(f"Could not create the settings folder {folder}: {error}"))
            return
        print(f"Settings folder: {folder} (copy optimal_settings_v<version>.json files here, "
              "then press ↻).")
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def show_update(self, result):
        """Result of `app.updates.check_for_update` (main thread)."""
        if not result:
            return
        if result["kind"] == "code":
            self.update_notice.setText(
                f"<b>A new version of the app is available ({result['tag']}).</b> "
                f"<a href='{result['url']}'>Download it</a> and replace this one.")
            self.update_notice.setVisible(True)
            print(f"New app version {result['tag']}: {result['url']}")
        if result["settings_files"]:
            print("New / updated settings files on GitHub (" + result["tag"] + "): "
                  + ", ".join(result["settings_files"])
                  + f". To use them without updating the app, download them into "
                    f"{pipeline.user_settings_dir()} and press ↻ next to Settings:")
            for name, url in result["settings_files"].items():
                print(f"  {name}: {url}")

    def append_log(self, text):
        self.log.moveCursor(QTextCursor.End)
        self.log.insertPlainText(text)
        self.log.ensureCursorVisible()

    def _set_busy(self, busy, message=""):
        self.read_button.setEnabled(not busy)
        self.run_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        for radio in self.mode_radio.values():
            radio.setEnabled(not busy)
        if message:
            self.status.setText(message)

    # ---- analysis mode -------------------------------------------------

    def mode(self):
        return next(m for m, radio in self.mode_radio.items() if radio.isChecked())

    @property
    def stain_table(self):
        return self.stain_tables[self.mode()]

    def _on_mode_changed(self):
        mode = self.mode()
        ld = mode == "ld"
        self.mode_description.setText(MODE_DESCRIPTIONS[mode])
        self.stain_stack.setCurrentWidget(self.stain_tables[mode])
        _set_row_visible(self.files_form, self.dead_path, ld)
        self.files_form.labelForField(self.input_path).setText(
            "Image (all channels)" if ld else "Image")
        self.input_path.edit.setPlaceholderText(
            "multichannel image with the LIVE and DEAD channels (or the LIVE image only)" if ld
            else "microscopy image (.nd2, .tif, .czi, .lif, .oib)")
        self.compartments.setVisible(not ld)
        self.opt_in_group.setVisible(not ld)
        self.ld_group.setVisible(ld)
        # the validated cell diameter of each analysis, unless one was typed
        defaults = {"nuclei": 20.0, "ld": 10.0}
        if self.cell_diameter.value() == defaults["nuclei" if ld else "ld"]:
            self.cell_diameter.setValue(defaults[mode])
        self._fill_settings_versions()
        self.stain_hint.setText(
            "<i>Pick each condition's channel and type its marker. Each marker is "
            "<b>nuclear</b> or <b>cytoplasmic</b>. A counterstain that should make a cell LIVE "
            "(e.g. Hoechst) goes in with <b>Add LIVE stain</b>.</i>" if ld else
            "<i>Tick Intracellular or Membrane for the cytoplasm / membrane stains.</i>")
        self.progress.setRange(0, len(pipeline.steps_for(mode)))
        self.progress.setValue(0)
        # Both stain tables are filled by Read file: switching keeps what was typed.

    def _update_steps_note(self, *_):
        skipped = [pipeline.PROCESSING_STEPS[k] for k, box in self.step_boxes.items()
                   if not box.isChecked()]
        changes = []
        if skipped:
            changes.append("skipped: " + ", ".join(skipped))
        if self._depth_correction_on():
            changes.append("depth correction on")
        self.steps_note.setText(
            "<span style='color:#e0a030'>" + "; ".join(changes).capitalize()
            + ". This departs from the validated settings.</span>" if changes else
            "<i>All steps run, no depth correction (validated settings). "
            "Untick a step to skip it.</i>")

    def _depth_correction_on(self):
        return self.depth_correction.isChecked() and self.step_boxes["normalize"].isChecked()

    # ---- paths ---------------------------------------------------------

    def _output_dir(self):
        input_file = self.input_path.text()
        if self.output_path.text():
            return self.output_path.text()
        return os.path.join(os.path.dirname(os.path.abspath(input_file)), DEFAULT_OUTPUT_NAME)

    def _current_key(self):
        dead = self.dead_path.text() if self.mode() == "ld" else ""
        image = self.input_path.text()
        return (os.path.abspath(image) if image else "", os.path.abspath(dead) if dead else "")

    def _check_input(self):
        path = self.input_path.text()
        if not path:
            raise UserError("Choose an input image first.")
        if not os.path.isfile(path):
            raise UserError(f"The input image does not exist:\n{path}")
        dead = self.dead_path.text() if self.mode() == "ld" else ""
        if dead and not os.path.isfile(dead):
            raise UserError(f"The DEAD image does not exist:\n{dead}")
        return os.path.abspath(path), (os.path.abspath(dead) if dead else None)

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

    # ---- read file -----------------------------------------------------

    def read_file(self):
        self._guard(self._read_file)

    def _read_file(self):
        path, dead = self._check_input()
        key = self._current_key()
        print(f"\n=== Read file: {os.path.basename(path)}"
              + (f" + DEAD {os.path.basename(dead)}" if dead else "") + " ===")
        worker = create_worker(pipeline.read_file_info, path, dead, _start_thread=False)
        worker.returned.connect(lambda info: self._guard(lambda: self._file_read_done(key, info)))
        worker.errored.connect(self._on_error)
        worker.finished.connect(lambda: self._set_busy(False))
        self._worker = worker
        self._set_busy(True, "Reading the file…")
        self.stop_button.setEnabled(False)
        worker.start()

    def _file_read_done(self, key, info):
        self._file_info, self._file_key = info, key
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
        self._set_roi_limits(info["shape"], info["is_2d"])
        if not info["channels"]:
            raise UserError("No channel names found in the file metadata: the stain table "
                            "cannot be filled in.")
        for mode in pipeline.MODES:
            self._fill_stain_table(mode)

        self._remove_preview()
        if self.draw_roi.isChecked():
            self._show_preview()
        missing = [a for a in "XYZ" if self.voxel[a].isEnabled()]
        self.status.setText(
            ("Type the missing voxel size (" + ", ".join(missing) + "), then " if missing else "")
            + "check the stain table (a marker name for every channel used) and press Run.")

    def _fill_stain_table(self, mode):
        info = self._file_info
        table = self.stain_tables[mode]
        rows, notes = None, []
        if self.use_setup.isChecked():
            saved = os.path.join(self._output_dir(), pipeline.stain_table_file(
                self.name_setup.text().strip() or "experiment", mode))
            rows, notes = table.load_saved(saved, info["channels"])
        table.set_rows(info["channels"], rows or table.default_rows(info["channels"]), notes)

    # ---- ROI -----------------------------------------------------------

    def _set_roi_limits(self, shape, is_2d):
        """ROI range of the image just read: start 0, end = the image size."""
        z, y, x, _ = shape
        self._syncing_roi = True
        try:
            for axis, size in (("x", x), ("y", y), ("z", z)):
                start, end = self.roi[f"{axis}0"], self.roi[f"{axis}1"]
                start.setRange(0, max(0, size - 1))
                end.setRange(1, max(1, size))
                start.setValue(0)
                end.setValue(size)
            for name in ("z0", "z1"):
                self.roi[name].setEnabled(not is_2d)
        finally:
            self._syncing_roi = False

    def _reset_roi(self):
        if self._file_info is None:
            return
        self._set_roi_limits(self._file_info["shape"], self._file_info["is_2d"])
        self._roi_typed()

    def _roi_values(self):
        return tuple(self.roi[k].value() for k in ("x0", "x1", "y0", "y1", "z0", "z1"))

    def _check_roi(self):
        x0, x1, y0, y1, z0, z1 = roi = self._roi_values()
        for axis, start, end in (("X", x0, x1), ("Y", y0, y1), ("Z", z0, z1)):
            if end <= start:
                raise UserError(f"ROI {axis}: the end ({end}) must be larger than the "
                                f"start ({start}).")
        return roi

    def _voxel_xyz(self):
        """Voxel size (X, Y, Z) in um: from the file, else as typed (1 if unknown)."""
        info = self._file_info or {"voxel_size": (None, None, None), "is_2d": False}
        out = []
        for axis, value in zip("XYZ", info["voxel_size"]):
            if axis == "Z" and info["is_2d"]:
                out.append(1.0)
            else:
                out.append(value or self.voxel[axis].value() or 1.0)
        return tuple(out)

    def _rect(self):
        x0, x1, y0, y1, _, _ = self._roi_values()
        return np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], dtype=float)

    def _on_draw_roi_toggled(self, checked):
        if not checked:
            self._remove_preview()
        elif self._file_info is None:
            self.status.setText("Press Read file: the image is shown to draw the ROI.")
        else:
            self._guard(self._show_preview)

    def _show_preview(self):
        path = self._file_info["input_file"]
        print("Loading the whole image to draw the ROI…")
        worker = create_worker(pipeline.load_preview, path, _start_thread=False)
        worker.returned.connect(lambda data: self._guard(lambda: self._preview_loaded(path, data)))
        worker.errored.connect(self._on_error)
        self._preview_worker = worker
        self.status.setText("Loading the image to draw the ROI…")
        worker.start()

    def _preview_loaded(self, path, data):
        if self._file_info is None or self._file_info["input_file"] != path \
                or not self.draw_roi.isChecked():
            return  # another file was read meanwhile, or the box was unticked
        self._remove_preview()
        r_x, r_y, r_z = self._voxel_xyz()
        names = self.stain_table.display_names()
        channels = self._file_info["channels"]
        default_colors = ("gray", "red", "green", "blue", "magenta", "cyan", "yellow")
        for c in range(data.shape[-1]):
            channel = channels[c] if c < len(channels) else f"Channel {c}"
            name, color = names.get(channel, (channel, None))
            colormap = nh._napari_colormap(color) if color else default_colors[c % 7]
            layer = self.viewer.add_image(data[..., c], name=f"Preview {name}",
                                          colormap=colormap, blending="additive",
                                          scale=(r_z, r_y, r_x))
            self._preview_layers.append(layer)
        _, y, x, _ = self._file_info["shape"]
        self._roi_layer = self.viewer.add_shapes(
            [self._rect()], shape_type="rectangle", name="ROI", edge_color="yellow",
            face_color="transparent", edge_width=max(2, round(0.004 * max(x, y))),
            scale=(r_y, r_x))
        self._roi_layer.events.data.connect(self._roi_drawn)
        self.viewer.layers.selection.active = self._roi_layer
        self._roi_layer.mode = "select"
        self._roi_layer.selected_data = {0}
        self.viewer.reset_view()
        self.status.setText("Drag the corners / edges of the yellow ROI rectangle (X and Y; "
                            "type the Z range in the panel), then press Run.")

    def _roi_drawn(self, event=None):
        """The rectangle was moved / resized: copy it to the ROI fields."""
        layer = self._roi_layer
        if self._syncing_roi or layer is None or self._file_info is None or not len(layer.data):
            return
        _, y_size, x_size, _ = self._file_info["shape"]
        verts = np.asarray(layer.data[-1])[:, -2:]
        y0, x0 = np.floor(verts.min(axis=0)).astype(int)
        y1, x1 = np.ceil(verts.max(axis=0)).astype(int)
        x0, x1 = int(np.clip(x0, 0, x_size - 1)), int(np.clip(x1, 1, x_size))
        y0, y1 = int(np.clip(y0, 0, y_size - 1)), int(np.clip(y1, 1, y_size))
        self._syncing_roi = True
        try:
            for name, value in (("x0", x0), ("x1", max(x1, x0 + 1)),
                                ("y0", y0), ("y1", max(y1, y0 + 1))):
                self.roi[name].setValue(value)
        finally:
            self._syncing_roi = False

    def _roi_typed(self, *_):
        """A ROI field was typed: move the rectangle to it."""
        layer = self._roi_layer
        if self._syncing_roi or layer is None or layer not in self.viewer.layers:
            return
        self._syncing_roi = True
        try:
            layer.selected_data = set(range(layer.nshapes))
            layer.remove_selected()
            layer.add([self._rect()], shape_type="rectangle", edge_color="yellow",
                      face_color="transparent")
        except Exception as error:  # noqa: BLE001 - only the drawing
            print(f"Could not move the ROI rectangle: {error}")
        finally:
            self._syncing_roi = False

    def _remove_preview(self):
        for layer in self._preview_layers + ([self._roi_layer] if self._roi_layer else []):
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self._preview_layers, self._roi_layer = [], None

    # ---- run -----------------------------------------------------------

    def settings(self, input_file, roi, live_file=None, dead_file=None):
        method = self.method.currentData()
        voxel = tuple(self.voxel[a].value() if self.voxel[a].isEnabled() else None for a in "XYZ")
        return pipeline.RunSettings(
            input_file=input_file,
            output_dir=self._output_dir(),
            stain_rows=self.stain_table.rows(),
            mode=self.mode(),
            settings_version=(self.settings_version.currentData() or {}).get("version", "best"),
            settings_path=(self.settings_version.currentData() or {}).get("path"),
            roi=roi,
            voxel_size=voxel,
            name_setup=self.name_setup.text().strip() or "experiment",
            use_setup=self.use_setup.isChecked(),
            manual_contrast=self.manual_contrast.isChecked(),
            nuclei_diameter=self.nuclei_diameter.value(),
            cell_diameter=self.cell_diameter.value(),
            trig_cellpose=method == "cellpose",
            trig_stardist=method == "stardist",
            trig_cellpose_cyto=self.cellpose_cyto.isChecked(),
            multilabel=self.multilabel.isChecked(),
            aggregate_distance_factor=self.aggregate.value(),
            pcm_thickness_factor=self.pcm.value(),
            ld_min_brightness=self.ld_min_brightness.value(),
            ld_edge_brightness=self.ld_edge_brightness.value(),
            ld_min_snr=self.ld_min_snr.value(),
            min_positive_fraction=self.min_positive_fraction.value(),
            ld_rule=self.ld_rule.currentData(),
            live_file=live_file,
            dead_file=dead_file,
            skip_steps=tuple(k for k, box in self.step_boxes.items() if not box.isChecked()),
            ld_filter_by_hand=self.ld_filter_by_hand.isChecked(),
            custom_settings=self._custom_settings(),
            export_vtk=self.export_vtk.isChecked(),
            export_stl=self.export_stl.isChecked(),
            export_fea=self.export_fea.isChecked(),
        )

    def _custom_settings(self):
        """Settings changed from the validated ones: depth correction and, in
        nuclei mode, the opt-in options ticked."""
        custom = {"z_atten_correction": True} if self._depth_correction_on() else {}
        if self.mode() == "nuclei":
            custom.update({key: pipeline.OPT_IN_SETTINGS[key]
                           for key, box in self.opt_in_boxes.items()
                           if box.isEnabled() and box.isChecked()})
        return custom

    def run(self):
        self._guard(self._run)

    def _run(self):
        path, dead = self._check_input()
        if self._file_info is None or self._file_key != self._current_key():
            raise UserError("Press Read file first (the stain table needs this file's channels).")
        errors, _ = self.stain_table.validate()
        if errors:
            raise UserError("Fix the stain table first:\n" + "\n".join(errors))
        roi = self._check_roi()
        s = self.settings(self._file_info["input_file"], roi,
                          live_file=path if dead else None, dead_file=dead)
        print(f"\n=== Run ({MODE_LABELS[s.mode]}, settings "
              f"{self.settings_version.currentText() or s.settings_version}): "
              f"{os.path.basename(s.input_file)} -> {s.output_dir} ===")
        if s.skip_steps:
            print("Skipped processing steps: " + ", ".join(
                pipeline.PROCESSING_STEPS[k] for k in s.skip_steps))

        self._clear_run_layers()
        for layer in self._preview_layers:  # the run shows the ROI itself
            layer.visible = False
        x0, x1, y0, y1, z0, z1 = roi
        self.results.clear(
            f"<b>{os.path.basename(path)}</b>" + (f" + {os.path.basename(dead)}" if dead else "")
            + f" — {MODE_LABELS[s.mode]}<br>ROI x {x0}–{x1}, y {y0}–{y1}, z {z0}–{z1}. "
              "<i>Running…</i>")
        self._show_results()
        self.progress.setRange(0, len(pipeline.steps_for(s.mode)))
        self.progress.setValue(0)
        worker = create_worker(pipeline.run_pipeline, s, _start_thread=False)
        worker.yielded.connect(self._on_event)
        worker.errored.connect(self._on_error)
        worker.aborted.connect(lambda: self.status.setText("Stopped."))
        worker.finished.connect(lambda: self._set_busy(False))
        worker.finished.connect(lambda: self.results.title.setText(
            self.results.title.text().replace("<i>Running…</i>", "<b>Stopped</b> (no results "
                                              "after the last step shown).")))
        self._worker = worker
        self._set_busy(True, "Starting…")
        worker.start()

    def stop(self):
        if self._contrast_dialog is not None:
            self._contrast_dialog.cancel()  # the run waits there: let it end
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
            elif isinstance(event, pipeline.ContrastRequest):
                self._open_contrast(event)
            elif isinstance(event, pipeline.Result):
                self.results.add(event)
            elif isinstance(event, pipeline.Finished):
                self.progress.setValue(self.progress.maximum())
                minutes, seconds = divmod(int(event.seconds), 60)
                self.status.setText(f"Done in {minutes} min {seconds} s: "
                                    f"{event.summary or f'{event.n_cells} cells'}. "
                                    f"Results in {event.output_dir}")
                print(f"\nDone. Results in {event.output_dir}")
                self.results.title.setText(self.results.title.text().replace(
                    "<i>Running…</i>", f"<b>Done</b> in {minutes} min {seconds} s."))
        except Exception as error:  # noqa: BLE001 - a display problem must not stop the run
            print(f"Could not show {getattr(event, 'name', event)}: {error}")

    def _show_results(self):
        self.results.show()
        self.results.raise_()

    def _open_contrast(self, request):
        """The run waits for the contrast: show the channels and the window."""
        try:
            for group in IMAGE_STAGES:
                self._set_group_visible(group, False)
            layers = []
            for channel in request.channels:
                options = dict(name=f"Contrast {channel['condition']} ({channel['marker']})",
                               colormap=channel["colormap"] or "gray", blending="additive",
                               scale=request.scale)
                if request.translate is not None:
                    options["translate"] = request.translate
                layer = self.viewer.add_image(channel["data"], **options)
                layer.contrast_limits_range = (0, 255)
                layer.contrast_limits = (channel["cont_min"], channel["cont_max"])
                layer.gamma = channel["gamma"]
                layers.append(layer)
            self._contrast_dialog = ContrastDialog(self, request, layers)
            self._contrast_dialog.show()
            self.status.setText("Waiting for the contrast: adjust each 'Contrast …' layer, "
                                "then press Confirm and continue.")
        except Exception:
            request.cancel()  # never leave the run waiting
            raise

    def _contrast_closed(self, layers, confirmed):
        self._contrast_dialog = None
        for layer in layers:
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        if self._shown_stage:
            self._set_group_visible(self._shown_stage, True)
        self.status.setText("Contrast set, continuing…" if confirmed else "Stopped.")

    def _add_layer(self, event):
        if event.name in self.viewer.layers:
            old = self.viewer.layers[event.name]
            for layers in self._groups.values():
                if old in layers:
                    layers.remove(old)
            self.viewer.layers.remove(old)
        common = dict(name=event.name, scale=event.scale, visible=event.visible, blending="additive")
        if event.translate is not None:
            common["translate"] = event.translate
        if event.kind == "labels":
            layer = self.viewer.add_labels(event.data, **common)
        else:
            extra = {}
            if event.contrast_limits is not None:
                extra["contrast_limits"] = event.contrast_limits
            layer = self.viewer.add_image(event.data, colormap=event.colormap or "gray",
                                          opacity=event.opacity, **extra, **common)
        try:
            layer.units = ("um",) * len(event.scale)
        except Exception:
            pass  # older napari: no layer units
        first = not any(self._groups.values())
        self._groups.setdefault(event.group, []).append(layer)
        if self._roi_layer is not None and self._roi_layer in self.viewer.layers:
            # keep the ROI rectangle on top
            self.viewer.layers.move(self.viewer.layers.index(self._roi_layer),
                                    len(self.viewer.layers))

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
            self._fit_view([layer])

    def _fit_view(self, layers):
        """Zoom onto *layers* (the ROI) so they fill the canvas. napari's
        reset_view would fit every layer, including the hidden whole-image
        preview, leaving the ROI small in a large empty view."""
        try:
            bounds = np.array([np.asarray(l.extent.world, dtype=float) for l in layers])
            lo, hi = bounds[:, 0, :].min(axis=0), bounds[:, 1, :].max(axis=0)
            center, size = (lo + hi) / 2, np.maximum(hi - lo, 1e-9)
            displayed = list(self.viewer.dims.displayed)
            if self.viewer.dims.ndisplay == 2 and len(center) > 2:
                self.viewer.dims.set_point(0, center[0])  # the middle slice of the ROI
            self.viewer.camera.center = tuple(center[displayed])
            canvas = np.asarray(getattr(self.viewer, "_canvas_size", None) or (600, 800),
                                dtype=float)
            self.viewer.camera.zoom = 0.95 * float(np.min(canvas / size[displayed[-2:]]))
        except Exception as error:  # noqa: BLE001 - fall back on napari's own fit
            print(f"(view fitted to all layers: {error})")
            self.viewer.reset_view()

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
    """Run both pipelines on a small synthetic image (used to check a packaged build)."""
    import tempfile

    import tifffile
    from scipy import ndimage as ndi

    import napari_builtins  # noqa: F401  - napari's readers/writers
    for module in ("aicsimageio", "nd2", "readlif", "oiffile", "pyvista", "meshio", "tetgen",
                   "meshlib.mrmeshpy", "SimpleITK", "xlsxwriter", "reportlab.platypus", "cv2"):
        __import__(module)

    # Update check: which changes need a new app
    assert updates.classify_changes(["helpers/notebook_helpers.py", "settings/a.json"])[0] == "code"
    assert updates.classify_changes(["settings/optimal_settings_v9.json", "README.md"]) == \
        ("settings", ["settings/optimal_settings_v9.json"])
    assert updates.classify_changes(["README.md", "NucleoSeg3D_v1.6.41.ipynb"])[0] is None
    print(f"Build info: {updates.build_info()}")

    import json
    import tempfile

    user_folder = tempfile.mkdtemp()
    os.environ["NUCLEOSEG3D_SETTINGS_DIR"] = user_folder
    bundled = pipeline.settings_versions()
    assert bundled and bundled[0]["best"], bundled
    # A settings file added to the settings folder (here: a copy of the best one,
    # under a test version with a lower score) is listed, not as the best.
    record = json.loads(open(bundled[0]["path"], encoding="utf-8").read())
    record["version"] = "0.0.1"
    record.setdefault("validation", {})["all"] = {"mean_f1": 0.01, "f1_50": 0.01}
    with open(os.path.join(user_folder, "optimal_settings_v0.0.1.json"), "w",
              encoding="utf-8") as f:
        json.dump(record, f)
    versions = pipeline.settings_versions()
    added = [v for v in versions if v["source"] == "added"]
    assert len(added) == 1 and not added[0]["best"] and versions[-1] is added[0], versions
    print("Settings: " + ", ".join(f"v{v['version']}{' (best)' if v['best'] else ''}"
                                   f" [{v['source']}]" for v in versions))
    assert bundled[0]["version"] == "1.6.43" and "nuclei_depth_window" in bundled[0]["options"]

    # LIVE/DEAD settings: LD v1.2.3 (app) is the best; an added LD file (on top of
    # the added nuclei settings 0.0.1) is listed, not as the best; LD v1.2.2 stays.
    from helpers import optimal_settings_ld as osld
    ld_bundled = pipeline.settings_versions("ld")
    assert ld_bundled[0]["best"] and ld_bundled[0]["version"] == "1.2.3", ld_bundled
    ld_record = json.loads(open(ld_bundled[0]["path"], encoding="utf-8").read())
    ld_record.update(version="0.0.2", nuclei_settings_version="0.0.1")
    with open(os.path.join(user_folder, "optimal_settings_ld_v0.0.2.json"), "w",
              encoding="utf-8") as f:
        json.dump(ld_record, f)
    ld_versions = pipeline.settings_versions("ld")
    assert [v["version"] for v in ld_versions] == ["1.2.3", "1.2.2", "0.0.2"], ld_versions
    ld_added = ld_versions[-1]
    assert ld_added["source"] == "added" and not ld_added["best"]
    # bright-signal filter: from the LD v1.2.3 file, from the panel when asked / with v1.2.2
    blank = dict(input_file="", output_dir="", stain_rows=[], mode="ld")
    opt = osld.load_ld_settings({}, ld_version="1.2.3", verbose=False)
    filt, by_hand = pipeline._ld_filter(pipeline.RunSettings(**blank), opt, osld)
    assert not by_hand and filt["min_brightness"] == {"nuclear": 0.1, "cytoplasmic": 0.2}, filt
    filt, by_hand = pipeline._ld_filter(
        pipeline.RunSettings(**blank, ld_filter_by_hand=True, ld_min_brightness=0.4), opt, osld)
    assert by_hand and filt["min_brightness"] == 0.4 and filt["depth_correction"] == 1.0, filt
    opt = pipeline._load_ld_opt(pipeline.RunSettings(**blank, settings_version="1.2.2"), osld)
    assert opt["ld_settings_version"] == "1.2.2"
    assert pipeline._ld_filter(pipeline.RunSettings(**blank), opt, osld)[1]
    opt = pipeline._load_ld_opt(pipeline.RunSettings(**blank), osld)  # 'best'
    assert opt["ld_settings_version"] == "1.2.3" and opt["_version"] == "1.6.42", opt["_version"]
    print("LIVE/DEAD settings: " + ", ".join(f"LD v{v['version']}"
                                            f"{' (best)' if v['best'] else ''} [{v['source']}]"
                                            for v in ld_versions))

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
        channels = info["channels"]
        assert len(channels) == 2, info
        assert pipeline.load_preview(path).shape == (16, 128, 128, 2)

        # Nuclei segmentation, whole image, depth correction and the opt-ins on
        rows = nh._default_stain_rows(channels)
        rows[0].update(marker="DAPI")
        rows[2].update(marker="ACTIN", intracellular=True)
        s = pipeline.RunSettings(input_file=path, output_dir=os.path.join(folder, "out"),
                                 stain_rows=rows, voxel_size=(0.5, 0.5, 1.0),
                                 nuclei_diameter=4.0, cell_diameter=8.0, use_setup=False,
                                 custom_settings={"z_atten_correction": True,
                                                  **pipeline.OPT_IN_SETTINGS})
        _smoke_run(s, "_segmentation.xlsx")

        # LIVE/DEAD on a ROI, contrast set "by hand", two processing steps skipped
        rows = [dict(condition="LIVE", marker="CALCEIN", channel=channels[1], color="green",
                     localization="cytoplasmic"),
                dict(condition="DEAD", marker="ETHD", channel=channels[0], color="red",
                     localization="nuclear")]
        errors, _ = nh.validate_ld_stain_rows(rows, channels)
        assert not errors, errors
        s = pipeline.RunSettings(input_file=path, output_dir=os.path.join(folder, "out_ld"),
                                 stain_rows=rows, mode="ld", roi=(8, 120, 8, 120, 0, 16),
                                 voxel_size=(0.5, 0.5, 1.0), nuclei_diameter=4.0,
                                 cell_diameter=8.0, use_setup=False, manual_contrast=True,
                                 settings_version=ld_added["version"],  # the added LD file
                                 settings_path=ld_added["path"],
                                 skip_steps=("contrast", "equalize"))
        _smoke_run(s, "_live_dead.xlsx")
    print(f"{APP_NAME} {APP_VERSION} smoke test OK (napari {napari.__version__}).")


def _smoke_run(s, expected_suffix):
    events = []
    for event in pipeline.run_pipeline(s):
        if isinstance(event, pipeline.ContrastRequest):
            # hand-set contrast: answer as the window would (a slightly wider window)
            event.answer({c["condition"]: (max(0, c["cont_min"] - 2), c["cont_max"], 1.1)
                          for c in event.channels})
        events.append(event)
    assert s.manual_contrast == any(isinstance(e, pipeline.ContrastRequest) for e in events)
    if s.manual_contrast:
        assert os.path.exists(os.path.join(s.output_dir, f"{s.name_setup}_setup.csv"))
    done = events[-1]
    assert isinstance(done, pipeline.Finished), done
    n_steps = sum(isinstance(e, pipeline.Step) for e in events)
    assert n_steps == len(pipeline.steps_for(s.mode)), n_steps
    n_layers = sum(isinstance(e, pipeline.Layer) for e in events)
    sections = {e.section for e in events if isinstance(e, pipeline.Result)}
    expected = {"Settings used", "Overview", "Output files"} | (
        {"LIVE/DEAD call"} if s.mode == "ld" else set())
    assert expected <= sections, sections
    outputs = sorted(os.listdir(done.output_dir))
    print(f"Smoke run ({s.mode}): {done.summary}, {n_layers} layers, outputs {outputs}")
    assert any(name.endswith(expected_suffix) for name in outputs), outputs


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
    # Closing the app while a run waits for the contrast: let the run end.
    from qtpy.QtWidgets import QApplication
    QApplication.instance().aboutToQuit.connect(
        lambda: panel._contrast_dialog is not None and panel._contrast_dialog._request.cancel())
    build = updates.build_info()
    print(f"{APP_NAME} {APP_VERSION}"
          + (f" (app {build.get('version')}, {build['commit'][:7]})" if build else " (from source)")
          + f", napari {napari.__version__}.\n"
          "Choose the analysis and an image, press Read file, check the stain table, "
          "then press Run.")
    if build:  # packaged app: is there a newer release? (in the background)
        worker = create_worker(updates.check_for_update, build, _start_thread=False)
        worker.returned.connect(panel.show_update)
        worker.start()
        panel._update_worker = worker  # keep a reference while it runs
    napari.run()


if __name__ == "__main__":
    main()
