"""Preview-and-adjust step for "Save plot…" (GitHub #46).

*Save plot…* opens :class:`ExportPreviewDialog`: the figure exactly as it will
be saved (publication text sizes, the chosen size), next to controls for its
*presentation* only — figure size (cm) and aspect ratio, colour style (light
print look or dark, optionally with a transparent background), text sizes, and
per axes the line width, title and axis labels, limits and scale, and the
legend. What is plotted, and in which colours, comes from the live plot and is
not editable here. *Save…* writes the adjusted figure; *Copy to clipboard*
puts it on the clipboard as an image. A tab remembers only the figure size
between saves; labels, ranges and the rest start from the live plot each time.

Design notes:

* The live figure is pickled once (:func:`snapshot`). Every change rebuilds the
  export figure from that snapshot and re-applies **all** settings
  (:func:`build_export_figure`), so edits never pile up on each other and
  *Reset* simply means "default settings". The on-screen figure is never
  touched, as before.
* The preview is the figure rendered through ``savefig`` (at a screen DPI) and
  shown as an image, so it is what the file will contain. A live Qt canvas
  would resize the figure to the widget and so change the layout being
  previewed.
* Settings and building are Qt-free (:class:`ExportSettings`,
  :func:`build_export_figure`) and unit-testable without a display.
"""

from __future__ import annotations

import io
import math
import pickle
import traceback
from dataclasses import dataclass, field, replace
from typing import Optional

import matplotlib.colors as mcolors
import matplotlib.dates as mdates

from ..qt import QtCore, QtGui, QtWidgets
from ..view import theme
from ..view.numbers import parse_number
from ._base import _enlarge_for_export, _is_light, _lighten_for_export

CM_PER_INCH = 2.54

#: Aspect-ratio presets (label, width / height); ``None`` = free.
ASPECT_PRESETS: list[tuple[str, Optional[float]]] = [
    ("Free", None),
    ("8:5", 8 / 5),
    ("4:3", 4 / 3),
    ("3:2", 3 / 2),
    ("16:9", 16 / 9),
    ("1:1", 1.0),
    ("2:1 (wide)", 2.0),
]

#: Legend locations offered (label, key). ``None`` keeps the plot's own
#: placement; ``"outside right"`` puts the legend beside the axes.
LEGEND_LOCATIONS: list[tuple[str, Optional[str]]] = [
    ("As in the plot", None),
    ("Best", "best"),
    ("Upper right", "upper right"),
    ("Upper left", "upper left"),
    ("Lower left", "lower left"),
    ("Lower right", "lower right"),
    ("Upper center", "upper center"),
    ("Lower center", "lower center"),
    ("Center left", "center left"),
    ("Center right", "center right"),
    ("Outside right", "outside right"),
]

#: Colour styles offered (label, key for :func:`theme.export_rc`).
STYLES: list[tuple[str, str]] = [("Light (print)", "light"), ("Dark", "dark")]

DATE_FORMAT = "yyyy-MM-dd HH:mm:ss"


# ---------------------------------------------------------------------------
# Settings (Qt-free)
# ---------------------------------------------------------------------------
@dataclass
class AxesSettings:
    """Presentation overrides for one axes. ``None`` keeps the plot's value.

    Attributes:
        title: Axes title ("" removes it).
        xlabel: x-axis label ("" removes it).
        ylabel: y-axis label ("" removes it).
        xlim: (min, max) in data units (Matplotlib date numbers on a time axis).
        ylim: (min, max) in data units.
        xscale: "linear" or "log".
        yscale: "linear" or "log".
        legend_visible: Show (True) or hide (False) the axes' legend.
        legend_loc: A key from :data:`LEGEND_LOCATIONS`.
        line_scale: Factor on this axes' data-line widths and marker sizes
            (``None``/1.0 = the standard export, which raises thin lines to
            the export profile's line width; relative emphasis is kept).
    """

    title: Optional[str] = None
    xlabel: Optional[str] = None
    ylabel: Optional[str] = None
    xlim: Optional[tuple[float, float]] = None
    ylim: Optional[tuple[float, float]] = None
    xscale: Optional[str] = None
    yscale: Optional[str] = None
    legend_visible: Optional[bool] = None
    legend_loc: Optional[str] = None
    line_scale: Optional[float] = None


@dataclass
class ExportSettings:
    """Everything the export dialog can change.

    Attributes:
        width_cm: Saved figure width in cm.
        height_cm: Saved figure height in cm.
        title_size: Axes-title font size (pt).
        label_size: Axis-label font size (pt).
        tick_size: Tick-label (and annotation) font size (pt).
        legend_size: Legend font size (pt).
        style: Colour style, a key of :data:`STYLES` ("light" = print look,
            "dark" = the GUI's dark look).
        transparent: Save without a background (figure and plot area), e.g.
            to lay the figure over a coloured slide.
        dpi: Resolution of raster (PNG) output.
        axes: Per-axes overrides, keyed by the axes' index in ``fig.axes``.
    """

    width_cm: float = 8 * CM_PER_INCH
    height_cm: float = 5 * CM_PER_INCH
    title_size: float = 20.0
    label_size: float = 18.0
    tick_size: float = 14.0
    legend_size: float = 14.0
    style: str = "light"
    transparent: bool = False
    dpi: int = theme.EXPORT_DPI
    axes: dict[int, AxesSettings] = field(default_factory=dict)

    @classmethod
    def defaults(cls, live_figure=None) -> "ExportSettings":
        """The settings that reproduce the pre-#46 export.

        Args:
            live_figure: When given, its on-screen size is the default export
                size (as the export has always used); otherwise 8 × 5 in.
        """
        rc = theme.export_rc()
        s = cls(
            title_size=float(rc["axes.titlesize"]),
            label_size=float(rc["axes.labelsize"]),
            tick_size=float(rc["xtick.labelsize"]),
            legend_size=float(rc["legend.fontsize"]),
        )
        if live_figure is not None:
            w_in, h_in = live_figure.get_size_inches()
            s.width_cm = round(float(w_in) * CM_PER_INCH, 1)
            s.height_cm = round(float(h_in) * CM_PER_INCH, 1)
        return s

    @property
    def size_cm(self) -> tuple[float, float]:
        """(width, height) in cm — the part a tab remembers between saves."""
        return (self.width_cm, self.height_cm)

    def rc(self) -> dict:
        """The export rc profile (colour style + this dialog's text sizes)."""
        rc = theme.export_rc(self.style)
        rc.update(
            {
                "axes.titlesize": self.title_size,
                "axes.labelsize": self.label_size,
                "xtick.labelsize": self.tick_size,
                "ytick.labelsize": self.tick_size,
                "legend.fontsize": self.legend_size,
            }
        )
        return rc

    def axes_for(self, index: int) -> AxesSettings:
        """The overrides for axes ``index``, created on first use."""
        return self.axes.setdefault(index, AxesSettings())


# ---------------------------------------------------------------------------
# Building the export figure (Qt-free)
# ---------------------------------------------------------------------------
def snapshot(fig) -> bytes:
    """Pickle the live figure once; :func:`build_export_figure` copies from it."""
    buf = io.BytesIO()
    pickle.dump(fig, buf)
    return buf.getvalue()


def build_export_figure(snap: bytes, settings: ExportSettings):
    """Build the figure to save: restyled, resized and with the overrides.

    Args:
        snap: Output of :func:`snapshot` for the live figure.
        settings: The export settings to apply.

    Returns:
        matplotlib.figure.Figure: An independent figure with an Agg canvas.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = pickle.loads(snap)
    FigureCanvasAgg(fig)
    rc = settings.rc()
    _lighten_for_export(fig, rc)  # recolours to whichever style rc carries
    if settings.style == "dark":
        _restyle_texts_for_dark(fig, rc)
    _enlarge_for_export(fig, rc)
    _scale_lines(fig, {i: s.line_scale for i, s in settings.axes.items()})
    fig.set_size_inches(
        settings.width_cm / CM_PER_INCH, settings.height_cm / CM_PER_INCH
    )
    for i, ax in enumerate(fig.axes):
        over = settings.axes.get(i)
        if over is not None:
            _apply_axes_settings(ax, over, rc)
    return fig


def _line_key(line) -> tuple:
    """(colour, line style) — how a legend key is matched to its data line."""
    try:
        color = tuple(round(c, 3) for c in mcolors.to_rgba(line.get_color()))
    except (ValueError, TypeError):
        color = None
    return (color, line.get_linestyle())


def _scale_lines(fig, factors: dict[int, Optional[float]]) -> None:
    """Multiply data-line widths and marker sizes, per axes (and legend keys).

    Runs after :func:`_enlarge_for_export`, so 1.0 is the standard export and
    lines keep their relative thickness. Grid lines and frames are untouched.

    A legend key follows the factor of the data line it stands for (same
    colour and line style) — e.g. the overlay tab's single legend lists lines
    from up to three y-axes; a key with no such line follows its own axes.

    Args:
        fig: The export figure.
        factors: ``fig.axes`` index -> factor (``None`` = 1.0).
    """
    factors = {
        i: f for i, f in factors.items() if f not in (None, 1.0) and i < len(fig.axes)
    }
    if not factors:
        return
    by_key: dict[tuple, float] = {}
    for i, ax in enumerate(fig.axes):
        f = factors.get(i, 1.0)
        for line in ax.get_lines():
            by_key.setdefault(_line_key(line), f)
            if f != 1.0:
                line.set_linewidth(line.get_linewidth() * f)
                line.set_markersize(line.get_markersize() * f)
    for i, ax in enumerate(fig.axes):
        leg = ax.get_legend()
        if leg is None:
            continue
        own = factors.get(i, 1.0)
        for line in leg.get_lines():
            f = by_key.get(_line_key(line), own)
            if f != 1.0:
                line.set_linewidth(line.get_linewidth() * f)
                line.set_markersize(line.get_markersize() * f)


def _restyle_texts_for_dark(fig, rc: dict) -> None:
    """Make free-standing text readable on the dark style.

    :func:`_lighten_for_export` darkens pale annotation text and whitens text
    boxes for the light style; on the dark style the opposite is needed.
    """
    txt = rc["text.color"]
    box_color = rc["legend.facecolor"]
    for t in (*fig.texts, *(t for ax in fig.axes for t in ax.texts)):
        if not _is_light(t.get_color()):
            t.set_color(txt)
        box = t.get_bbox_patch()
        if box is not None and _is_light(box.get_facecolor()):
            box.set_facecolor(box_color)


def _apply_axes_settings(ax, s: AxesSettings, rc: dict) -> None:
    """Apply one axes' overrides (scale before limits, so log limits hold)."""
    kind = axes_kind(ax)
    if s.title is not None:
        # set_title resets the font to rcParams, so pass the export style.
        ax.set_title(
            s.title,
            fontsize=rc["axes.titlesize"],
            fontweight=rc["axes.titleweight"],
            color=rc["text.color"],
        )
    if s.xlabel is not None and kind != "colorbar":
        ax.set_xlabel(s.xlabel)
    if s.ylabel is not None:
        ax.set_ylabel(s.ylabel)
    if kind == "plain":
        for axis, scale, lim in (("x", s.xscale, s.xlim), ("y", s.yscale, s.ylim)):
            if scale is not None:
                getattr(ax, f"set_{axis}scale")(scale)
            if lim is not None:
                is_log = getattr(ax, f"get_{axis}scale")() == "log"
                if not (is_log and min(lim) <= 0):  # log needs positive limits
                    getattr(ax, f"set_{axis}lim")(*lim)
    leg = ax.get_legend()
    if leg is not None:
        if s.legend_visible is not None:
            leg.set_visible(s.legend_visible)
        if s.legend_loc == "outside right":
            leg.set_loc("upper left")
            leg.set_bbox_to_anchor((1.02, 1.0))
        elif s.legend_loc is not None:
            leg.set_loc(s.legend_loc)
            leg.set_bbox_to_anchor(None)


def axes_kind(ax) -> str:
    """Classify an axes: "colorbar", "3d", "polar" or "plain".

    Only the label is editable on a colour bar (its range follows the plot's
    colour scaling), and limits/scale are left to the 3-D pane's and the wind
    rose's own controls.
    """
    if getattr(ax, "_colorbar", None) is not None:
        return "colorbar"
    if getattr(ax, "name", "") in ("3d", "polar"):
        return getattr(ax, "name")
    return "plain"


def is_date_axis(axis) -> bool:
    """True when a Matplotlib axis shows dates (so limits are date-times)."""
    if isinstance(axis.get_major_locator(), mdates.DateLocator):
        return True
    conv = axis.get_converter()
    return conv is not None and "date" in type(conv).__name__.lower()


def describe_axes(fig) -> list[tuple[int, str]]:
    """Visible axes as (index, label) pairs for the axes picker."""
    out = []
    panel = 0
    seen_pos: list[tuple] = []
    twins: dict[tuple, int] = {}
    for i, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        kind = axes_kind(ax)
        name = ax.get_ylabel() or ax.get_title() or ""
        if kind == "colorbar":
            label = f"Colour bar{': ' + name if name else ''}"
        else:
            pos = tuple(round(v, 4) for v in ax.get_position().bounds)
            if pos in seen_pos:  # a twinx() overlay on an earlier panel
                twins[pos] = twins.get(pos, 0) + 1
                which = "right axis" if twins[pos] == 1 else "2nd right axis"
                if twins[pos] > 2:
                    which = f"right axis {twins[pos]}"
                label = f"Panel {seen_pos.index(pos) + 1}, {which}"
            else:
                seen_pos.append(pos)
                panel += 1
                label = f"Panel {panel}"
            if name:
                label += f": {name}"
        out.append((i, label))
    return out


def shared_x_groups(fig) -> dict[int, list[int]]:
    """For each axes index, the indices sharing its x-axis (itself included).

    Setting x-limits/scale on one panel of a shared stack moves them all, so
    the dialog writes the override to the whole group.
    """
    axes = fig.axes
    groups = {}
    for i, ax in enumerate(axes):
        sib = ax.get_shared_x_axes().get_siblings(ax)
        groups[i] = [j for j, other in enumerate(axes) if other in sib]
    return groups


def _background_kwargs(fig, transparent: bool) -> dict:
    """``savefig`` keywords for the figure's background (or none at all)."""
    if transparent:
        return {"transparent": True}
    return {"facecolor": fig.get_facecolor()}


def render_png(fig, dpi: float, transparent: bool = False) -> bytes:
    """Render ``fig`` exactly as :func:`save_export` would, as PNG bytes."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, **_background_kwargs(fig, transparent))
    return buf.getvalue()


def save_export(snap: bytes, settings: ExportSettings, path: str) -> None:
    """Build and save the export figure (format from the file extension)."""
    fig = build_export_figure(snap, settings)
    fig.savefig(path, dpi=settings.dpi, **_background_kwargs(fig, settings.transparent))


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------
def _num_text(v: float) -> str:
    """Compact text for a limit value."""
    return f"{v:.6g}"


class _LimitPair(QtWidgets.QWidget):
    """Min/max entry for one axis: numbers, or date-times on a time axis."""

    edited = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._num = [QtWidgets.QLineEdit(), QtWidgets.QLineEdit()]
        self._date = [QtWidgets.QDateTimeEdit(), QtWidgets.QDateTimeEdit()]
        for w in self._num:
            w.setPlaceholderText("auto")
            w.editingFinished.connect(self.edited)
        for w in self._date:
            w.setDisplayFormat(DATE_FORMAT)
            w.setCalendarPopup(True)
            w.editingFinished.connect(self.edited)
        for w in (self._num[0], self._date[0]):
            lay.addWidget(w)
        lay.addWidget(QtWidgets.QLabel("to"))
        for w in (self._num[1], self._date[1]):
            lay.addWidget(w)
        self.auto_btn = QtWidgets.QToolButton()
        self.auto_btn.setText("Auto")
        self.auto_btn.setToolTip("Use the plot's own range")
        lay.addWidget(self.auto_btn)
        self._is_date = False
        self.set_date_mode(False)

    def set_date_mode(self, is_date: bool) -> None:
        """Show date-time fields (time axis) or number fields."""
        self._is_date = is_date
        for w in self._num:
            w.setVisible(not is_date)
        for w in self._date:
            w.setVisible(is_date)

    def set_values(self, lo: float, hi: float) -> None:
        """Fill the fields from data-unit limits."""
        if self._is_date:
            for w, v in zip(self._date, (lo, hi)):
                d = mdates.num2date(v).replace(tzinfo=None)
                w.setDateTime(QtCore.QDateTime(d))
        else:
            for w, v in zip(self._num, (lo, hi)):
                w.setText(_num_text(v))

    def values(self) -> Optional[tuple[float, float]]:
        """The entered limits in data units, or ``None`` if incomplete."""
        if self._is_date:
            lo, hi = (mdates.date2num(w.dateTime().toPyDateTime()) for w in self._date)
            return (lo, hi) if hi > lo else None
        lo, hi = (parse_number(w.text()) for w in self._num)
        if lo is None or hi is None or hi <= lo:
            return None
        return (lo, hi)


class ExportPreviewDialog(QtWidgets.QDialog):
    """Preview the export of a figure, adjust its presentation, then save it.

    After ``exec_()`` returns ``Accepted``, :attr:`saved_path` holds the file
    written and :attr:`ExportSettings.size_cm` of :attr:`settings` the figure
    size to offer next time. Everything else starts from the live plot again.
    """

    def __init__(
        self,
        parent,
        live_figure,
        default_stem: str,
        remembered_size: Optional[tuple[float, float]] = None,
    ):
        """Snapshot the figure and build the preview + controls.

        Args:
            parent: Parent widget (the plot tab).
            live_figure: The on-screen figure to export (never modified).
            default_stem: Suggested file-name stem for the save dialog.
            remembered_size: (width, height) in cm from this tab's last save,
                if any; otherwise the plot's on-screen size.
        """
        super().__init__(parent)
        self.setWindowTitle("Save plot — preview")
        self.saved_path: Optional[str] = None
        self._stem = default_stem
        self._snap = snapshot(live_figure)
        self._defaults = ExportSettings.defaults(live_figure)
        self.settings = replace(self._defaults, axes={})
        if remembered_size is not None:
            self.settings.width_cm, self.settings.height_cm = remembered_size

        # The default build supplies the "as plotted" values shown in fields.
        self._ref_fig = build_export_figure(self._snap, replace(self.settings))
        self._axes_list = describe_axes(self._ref_fig)
        self._shared_x = shared_x_groups(self._ref_fig)

        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._render)

        self._build_ui()
        self._load_figure_fields()
        self._select_axes(0)
        self.resize(1300, 720)
        self._schedule()

    # -- layout ------------------------------------------------------------
    def _build_ui(self) -> None:
        """Preview on the left, controls on the right, buttons below."""
        outer = QtWidgets.QVBoxLayout(self)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        outer.addWidget(split, stretch=1)

        self.preview = QtWidgets.QLabel()
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview.setMinimumSize(480, 320)
        self.preview.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored
        )
        self.preview.setStyleSheet("background: palette(mid);")
        split.addWidget(self.preview)

        side = QtWidgets.QWidget()
        form_col = QtWidgets.QVBoxLayout(side)
        form_col.addWidget(self._figure_group())
        form_col.addWidget(self._text_group())
        form_col.addWidget(self._axes_group())
        form_col.addStretch(1)
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: palette(mid);")
        form_col.addWidget(self.status)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side)
        # Wide enough for two date-time range fields without a scrollbar.
        scroll.setMinimumWidth(500)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        split.addWidget(scroll)
        split.setSizes([780, 520])

        buttons = QtWidgets.QDialogButtonBox()
        reset = buttons.addButton("Reset all", QtWidgets.QDialogButtonBox.ResetRole)
        reset.clicked.connect(self._reset_all)
        self.copy_btn = buttons.addButton(
            "Copy to clipboard", QtWidgets.QDialogButtonBox.ActionRole
        )
        self.copy_btn.setToolTip(
            "Copy the figure as an image (at the export resolution) to paste "
            "into Word, PowerPoint, an e-mail…"
        )
        self.copy_btn.clicked.connect(self._copy)
        buttons.addButton(QtWidgets.QDialogButtonBox.Cancel)
        self.save_btn = buttons.addButton(
            "Save…", QtWidgets.QDialogButtonBox.AcceptRole
        )
        self.save_btn.setDefault(True)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    def _spin(self, lo, hi, step, decimals, suffix="") -> QtWidgets.QDoubleSpinBox:
        """A double spin box that re-renders on change."""
        w = QtWidgets.QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setDecimals(decimals)
        if suffix:
            w.setSuffix(suffix)
        w.valueChanged.connect(self._figure_fields_changed)
        return w

    def _figure_group(self) -> QtWidgets.QGroupBox:
        """Figure size and aspect ratio."""
        box = QtWidgets.QGroupBox("Figure")
        form = QtWidgets.QFormLayout(box)
        self.width_spin = self._spin(3.0, 60.0, 0.5, 1, " cm")
        self.height_spin = self._spin(3.0, 60.0, 0.5, 1, " cm")
        self.aspect_combo = QtWidgets.QComboBox()
        for label, _ in ASPECT_PRESETS:
            self.aspect_combo.addItem(label)
        self.aspect_combo.currentIndexChanged.connect(self._aspect_changed)
        self.style_combo = QtWidgets.QComboBox()
        for label, _ in STYLES:
            self.style_combo.addItem(label)
        self.style_combo.setToolTip(
            "Light: white background for reports and papers. Dark: the GUI's "
            "dark look, e.g. for dark presentation slides."
        )
        self.style_combo.currentIndexChanged.connect(self._style_changed)
        self.transparent_check = QtWidgets.QCheckBox("Transparent background")
        self.transparent_check.setToolTip(
            "Save without a background colour, so the slide or page shows "
            "through (PNG, PDF and SVG). Pick the style whose text colour suits "
            "what the figure will be placed on."
        )
        self.transparent_check.toggled.connect(self._style_changed)
        form.addRow("Width:", self.width_spin)
        form.addRow("Height:", self.height_spin)
        form.addRow("Aspect ratio:", self.aspect_combo)
        form.addRow("Colours:", self.style_combo)
        form.addRow("", self.transparent_check)
        return box

    def _text_group(self) -> QtWidgets.QGroupBox:
        """Font sizes of the four text roles."""
        box = QtWidgets.QGroupBox("Text sizes")
        form = QtWidgets.QFormLayout(box)
        self.title_spin = self._spin(4, 48, 1, 0, " pt")
        self.label_spin = self._spin(4, 48, 1, 0, " pt")
        self.tick_spin = self._spin(4, 48, 1, 0, " pt")
        self.legend_spin = self._spin(4, 48, 1, 0, " pt")
        form.addRow("Titles:", self.title_spin)
        form.addRow("Axis labels:", self.label_spin)
        form.addRow("Tick labels:", self.tick_spin)
        form.addRow("Legend:", self.legend_spin)
        return box

    def _axes_group(self) -> QtWidgets.QGroupBox:
        """Per-axes title, labels, limits, scale and legend."""
        box = QtWidgets.QGroupBox("Axes")
        form = QtWidgets.QFormLayout(box)
        self.axes_combo = QtWidgets.QComboBox()
        for _, label in self._axes_list:
            self.axes_combo.addItem(label)
        self.axes_combo.currentIndexChanged.connect(self._select_axes)
        self.axes_combo.setVisible(len(self._axes_list) > 1)
        if len(self._axes_list) > 1:
            form.addRow("Edit:", self.axes_combo)

        self.title_edit = QtWidgets.QLineEdit()
        self.title_edit.setPlaceholderText("(no title)")
        self.xlabel_edit = QtWidgets.QLineEdit()
        self.ylabel_edit = QtWidgets.QLineEdit()
        for w in (self.title_edit, self.xlabel_edit, self.ylabel_edit):
            w.editingFinished.connect(self._axes_text_changed)
        form.addRow("Title:", self.title_edit)
        form.addRow("x label:", self.xlabel_edit)
        form.addRow("y label:", self.ylabel_edit)

        self.xlim = _LimitPair()
        self.ylim = _LimitPair()
        self.xlim.edited.connect(lambda: self._limits_changed("x"))
        self.ylim.edited.connect(lambda: self._limits_changed("y"))
        self.xlim.auto_btn.clicked.connect(lambda: self._limits_auto("x"))
        self.ylim.auto_btn.clicked.connect(lambda: self._limits_auto("y"))
        form.addRow("x range:", self.xlim)
        form.addRow("y range:", self.ylim)

        self.xscale_combo = QtWidgets.QComboBox()
        self.yscale_combo = QtWidgets.QComboBox()
        for combo, axis in ((self.xscale_combo, "x"), (self.yscale_combo, "y")):
            combo.addItems(["linear", "log"])
            combo.currentTextChanged.connect(
                lambda text, a=axis: self._scale_changed(a, text)
            )
        form.addRow("x scale:", self.xscale_combo)
        form.addRow("y scale:", self.yscale_combo)

        line_row = QtWidgets.QWidget()
        line_lay = QtWidgets.QHBoxLayout(line_row)
        line_lay.setContentsMargins(0, 0, 0, 0)
        self.line_spin = QtWidgets.QDoubleSpinBox()
        self.line_spin.setRange(25, 400)
        self.line_spin.setSingleStep(10)
        self.line_spin.setDecimals(0)
        self.line_spin.setSuffix(" %")
        self.line_spin.setToolTip(
            "Width of this axes' plotted lines (and marker size), relative to "
            "the standard export. Thicker and thinner lines keep their "
            "difference; legend keys follow their lines."
        )
        self.line_spin.valueChanged.connect(self._line_changed)
        self.line_all_btn = QtWidgets.QToolButton()
        self.line_all_btn.setText("All axes")
        self.line_all_btn.setToolTip("Use this line width on every axes")
        self.line_all_btn.clicked.connect(self._line_all)
        line_lay.addWidget(self.line_spin, stretch=1)
        line_lay.addWidget(self.line_all_btn)
        form.addRow("Line width:", line_row)

        self.legend_check = QtWidgets.QCheckBox("Show legend")
        self.legend_check.toggled.connect(self._legend_changed)
        self.legend_loc_combo = QtWidgets.QComboBox()
        for label, _ in LEGEND_LOCATIONS:
            self.legend_loc_combo.addItem(label)
        self.legend_loc_combo.currentIndexChanged.connect(self._legend_changed)
        form.addRow("Legend:", self.legend_check)
        form.addRow("Legend position:", self.legend_loc_combo)
        return box

    # -- filling fields ----------------------------------------------------
    def _load_figure_fields(self) -> None:
        """Put the figure-level settings into their fields."""
        s = self.settings
        pairs = (
            (self.width_spin, s.width_cm),
            (self.height_spin, s.height_cm),
            (self.title_spin, s.title_size),
            (self.label_spin, s.label_size),
            (self.tick_spin, s.tick_size),
            (self.legend_spin, s.legend_size),
        )
        for w, v in pairs:
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.style_combo.blockSignals(True)
        self.style_combo.setCurrentIndex([k for _, k in STYLES].index(s.style))
        self.style_combo.blockSignals(False)
        self.transparent_check.blockSignals(True)
        self.transparent_check.setChecked(s.transparent)
        self.transparent_check.blockSignals(False)
        ratio = s.width_cm / s.height_cm
        idx = next(
            (
                i
                for i, (_, r) in enumerate(ASPECT_PRESETS)
                if r is not None and math.isclose(r, ratio, rel_tol=1e-3)
            ),
            0,
        )
        self.aspect_combo.blockSignals(True)
        self.aspect_combo.setCurrentIndex(idx)
        self.aspect_combo.blockSignals(False)

    def _current_index(self) -> Optional[int]:
        """``fig.axes`` index of the axes being edited."""
        row = self.axes_combo.currentIndex()
        if not self._axes_list:
            return None
        return self._axes_list[max(row, 0)][0]

    def _select_axes(self, _row: int) -> None:
        """Fill the per-axes fields for the picked axes."""
        i = self._current_index()
        widgets = (
            self.title_edit,
            self.xlabel_edit,
            self.ylabel_edit,
            self.xlim,
            self.ylim,
            self.xscale_combo,
            self.yscale_combo,
            self.legend_check,
            self.legend_loc_combo,
            self.line_spin,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            self._fill_axes_fields(i)
        finally:
            for w in widgets:
                w.blockSignals(False)

    def _fill_axes_fields(self, i: Optional[int]) -> None:
        """Show axes ``i``'s values: the override if set, else as plotted."""
        if i is None:
            return
        ref = self._ref_fig.axes[i]
        s = self.settings.axes.get(i, AxesSettings())
        kind = axes_kind(ref)

        def pick(over, plotted):
            return plotted if over is None else over

        self.title_edit.setText(pick(s.title, ref.get_title()))
        self.xlabel_edit.setText(pick(s.xlabel, ref.get_xlabel()))
        self.ylabel_edit.setText(pick(s.ylabel, ref.get_ylabel()))
        self.xlabel_edit.setEnabled(kind != "colorbar")

        plain = kind == "plain"
        for axis, pair, combo in (
            ("x", self.xlim, self.xscale_combo),
            ("y", self.ylim, self.yscale_combo),
        ):
            pair.setEnabled(plain)
            combo.setEnabled(plain)
            pair.set_date_mode(is_date_axis(getattr(ref, f"{axis}axis")))
            lim = getattr(s, f"{axis}lim") or getattr(ref, f"get_{axis}lim")()
            pair.set_values(*lim)
            scale = getattr(s, f"{axis}scale") or getattr(ref, f"get_{axis}scale")()
            combo.setCurrentText(scale if scale in ("linear", "log") else "linear")
            # A time axis can't be log; other scales (symlog…) are left alone.
            combo.setEnabled(plain and not pair._is_date)

        leg = ref.get_legend()
        self.legend_check.setEnabled(leg is not None)
        self.legend_loc_combo.setEnabled(leg is not None)
        vis = s.legend_visible
        self.legend_check.setChecked(
            bool(leg is not None and (leg.get_visible() if vis is None else vis))
        )
        keys = [k for _, k in LEGEND_LOCATIONS]
        self.legend_loc_combo.setCurrentIndex(keys.index(s.legend_loc))

        has_lines = bool(ref.get_lines())
        self.line_spin.setEnabled(has_lines)
        self.line_all_btn.setEnabled(has_lines)
        self.line_spin.setValue((s.line_scale or 1.0) * 100.0)

    # -- reacting to edits ---------------------------------------------------
    def _figure_fields_changed(self, *_args) -> None:
        """Size or text-size field changed."""
        s = self.settings
        ratio = ASPECT_PRESETS[self.aspect_combo.currentIndex()][1]
        if ratio is not None and self.sender() is self.width_spin:
            self.height_spin.blockSignals(True)
            self.height_spin.setValue(self.width_spin.value() / ratio)
            self.height_spin.blockSignals(False)
        elif ratio is not None and self.sender() is self.height_spin:
            self.aspect_combo.blockSignals(True)
            self.aspect_combo.setCurrentIndex(0)  # a typed height frees it
            self.aspect_combo.blockSignals(False)
        s.width_cm = self.width_spin.value()
        s.height_cm = self.height_spin.value()
        s.title_size = self.title_spin.value()
        s.label_size = self.label_spin.value()
        s.tick_size = self.tick_spin.value()
        s.legend_size = self.legend_spin.value()
        self._schedule()

    def _style_changed(self, *_args) -> None:
        """Colour style or transparent background changed."""
        self.settings.style = STYLES[self.style_combo.currentIndex()][1]
        self.settings.transparent = self.transparent_check.isChecked()
        self._schedule()

    def _line_scale_value(self) -> Optional[float]:
        """The line-width field as a factor (``None`` for the standard 100 %)."""
        f = self.line_spin.value() / 100.0
        return None if math.isclose(f, 1.0) else f

    def _line_changed(self, *_args) -> None:
        """Line width of the edited axes changed."""
        i = self._current_index()
        if i is None:
            return
        self.settings.axes_for(i).line_scale = self._line_scale_value()
        self._schedule()

    def _line_all(self) -> None:
        """Apply the shown line width to every axes that has lines."""
        f = self._line_scale_value()
        for i, _ in self._axes_list:
            if self._ref_fig.axes[i].get_lines():
                self.settings.axes_for(i).line_scale = f
        self._schedule()

    def _aspect_changed(self, row: int) -> None:
        """Aspect preset picked: keep the width, derive the height."""
        ratio = ASPECT_PRESETS[row][1]
        if ratio is not None:
            self.height_spin.setValue(self.width_spin.value() / ratio)

    def _axes_text_changed(self) -> None:
        """Title or label edited: store it unless it equals the plotted text."""
        i = self._current_index()
        if i is None:
            return
        ref = self._ref_fig.axes[i]
        s = self.settings.axes_for(i)
        for attr, edit, plotted in (
            ("title", self.title_edit, ref.get_title()),
            ("xlabel", self.xlabel_edit, ref.get_xlabel()),
            ("ylabel", self.ylabel_edit, ref.get_ylabel()),
        ):
            text = edit.text()
            setattr(s, attr, None if text == plotted else text)
        self._schedule()

    def _x_group(self, i: int, axis: str) -> list[int]:
        """Axes that a limit/scale change on ``axis`` of ``i`` must reach."""
        return self._shared_x.get(i, [i]) if axis == "x" else [i]

    def _limits_changed(self, axis: str) -> None:
        """A range field was edited."""
        i = self._current_index()
        if i is None:
            return
        pair = self.xlim if axis == "x" else self.ylim
        lim = pair.values()
        if lim is None:
            self.status.setText(f"The {axis} range needs a minimum below the maximum.")
            return
        scale_combo = self.xscale_combo if axis == "x" else self.yscale_combo
        if scale_combo.currentText() == "log" and lim[0] <= 0:
            self.status.setText(f"A log {axis} axis needs a range above zero.")
            return
        self.status.setText("")
        for j in self._x_group(i, axis):
            setattr(self.settings.axes_for(j), f"{axis}lim", lim)
        self._schedule()

    def _limits_auto(self, axis: str) -> None:
        """Back to the plot's own range for ``axis``."""
        i = self._current_index()
        if i is None:
            return
        for j in self._x_group(i, axis):
            setattr(self.settings.axes_for(j), f"{axis}lim", None)
        self._select_axes(self.axes_combo.currentIndex())
        self._schedule()

    def _scale_changed(self, axis: str, text: str) -> None:
        """Linear/log picked."""
        i = self._current_index()
        if i is None:
            return
        plotted = getattr(self._ref_fig.axes[i], f"get_{axis}scale")()
        for j in self._x_group(i, axis):
            setattr(
                self.settings.axes_for(j),
                f"{axis}scale",
                None if text == plotted else text,
            )
        self._schedule()

    def _legend_changed(self, *_args) -> None:
        """Legend shown/hidden or moved."""
        i = self._current_index()
        if i is None:
            return
        s = self.settings.axes_for(i)
        leg = self._ref_fig.axes[i].get_legend()
        shown = self.legend_check.isChecked()
        s.legend_visible = None if leg is None or shown == leg.get_visible() else shown
        s.legend_loc = LEGEND_LOCATIONS[self.legend_loc_combo.currentIndex()][1]
        self._schedule()

    def _reset_all(self) -> None:
        """Back to the default export: on-screen size, standard text and lines,
        and no per-axes edits."""
        self.settings = replace(self._defaults, axes={})
        self._load_figure_fields()
        self._select_axes(self.axes_combo.currentIndex())
        self.status.setText("")
        self._schedule()

    # -- preview -------------------------------------------------------------
    def _schedule(self) -> None:
        """Re-render shortly (coalesces bursts of edits)."""
        self._timer.start()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        """Refit the preview image to the new size."""
        super().resizeEvent(event)
        self._schedule()

    def _render(self) -> None:
        """Rebuild the export figure and show it scaled to the preview area."""
        s = self.settings
        w_in, h_in = s.width_cm / CM_PER_INCH, s.height_cm / CM_PER_INCH
        dpr = self.preview.devicePixelRatioF()
        avail_w = max(self.preview.width() - 16, 50)
        avail_h = max(self.preview.height() - 16, 50)
        dpi = max(20.0, min(avail_w / w_in, avail_h / h_in)) * dpr
        try:
            png = render_png(build_export_figure(self._snap, s), dpi, s.transparent)
        except Exception as exc:  # e.g. invalid mathtext typed in a label
            self.status.setText(f"Can't draw this: {exc}")
            self.save_btn.setEnabled(False)
            return
        self.save_btn.setEnabled(True)
        pix = QtGui.QPixmap()
        pix.loadFromData(png, "PNG")
        pix.setDevicePixelRatio(dpr)
        self.preview.setPixmap(pix)

    # -- saving --------------------------------------------------------------
    def _save(self) -> None:
        """Ask for a file name and save the adjusted figure."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save plot",
            f"{self._stem}.png",
            "PNG image (*.png);;PDF document (*.pdf);;SVG image (*.svg)",
        )
        if not path:
            return
        try:
            save_export(self._snap, self.settings, path)
        except Exception:
            QtWidgets.QMessageBox.warning(
                self, "Save failed", traceback.format_exc(limit=2)
            )
            return
        self.saved_path = path
        self.accept()

    def _copy(self) -> None:
        """Put the figure on the clipboard as an image at the export DPI."""
        try:
            fig = build_export_figure(self._snap, self.settings)
            png = render_png(fig, self.settings.dpi, self.settings.transparent)
        except Exception:
            QtWidgets.QMessageBox.warning(
                self, "Copy failed", traceback.format_exc(limit=2)
            )
            return
        image = QtGui.QImage.fromData(png, "PNG")
        QtWidgets.QApplication.clipboard().setImage(image)
        self.status.setText(
            f"Copied to the clipboard ({image.width()} × {image.height()} px)."
        )


__all__ = [
    "AxesSettings",
    "ExportPreviewDialog",
    "ExportSettings",
    "build_export_figure",
    "save_export",
    "snapshot",
]
