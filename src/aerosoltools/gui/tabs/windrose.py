"""Wind-rose tab: where a measured quantity comes from (second tab row).

Combines the wind of a weather-station dataset (``W_direction`` and
``W_speed``) with a parameter from any loaded dataset, using the core
:func:`~aerosoltools.wind_rose` (colour = mean of the parameter per wind
direction × wind speed cell) or :func:`~aerosoltools.wind_rose_inv` (radius =
distance the air travelled in a chosen time, so the hot cells point to the
source's location upwind).
"""

from __future__ import annotations

import contextlib
import io
import traceback

import pandas as pd

from ..._core.metrics import BASIS_QUANTITY, QUANTITY_BASIS
from ...intercomparison import wind_rose, wind_rose_inv
from ..logic import helpers
from ..qt import QtWidgets
from ..view.flow import ControlsFlow
from ..view.widgets import repopulate_combo
from ._base import _PlotTab

#: Wind-direction sectors offered (8 = N, NE, E, …).
_SECTORS = [8, 16, 36]

#: Averaging steps offered for pairing the wind with the parameter.
_STEPS = ["1min", "5min", "10min", "15min", "30min", "1h"]

#: Rose types (label, inverse?).
_MODES = [("Wind speed (standard)", False), ("Source distance (inverse)", True)]

#: Font sizes the core's wind-rose texts are brought down to on screen (the
#: core sizes them for a stand-alone figure; the export enlarges them again).
_TITLE_PT = 10
_NOTE_PT = 9


def has_wind(obj) -> bool:
    """True when a dataset carries both wind direction and wind speed."""
    cols = getattr(obj, "data", pd.DataFrame()).columns
    return "W_direction" in cols and "W_speed" in cols


def native_step(obj) -> str:
    """A dataset's logging step as one of :data:`_STEPS` (the closest one)."""
    t = pd.DatetimeIndex(obj.time)
    if len(t) < 2:
        return "1min"
    seconds = pd.Series(t).diff().dropna().median().total_seconds()
    return min(_STEPS, key=lambda s: abs(pd.Timedelta(s).total_seconds() - seconds))


def colour_parameters(obj) -> list:
    """Numeric channels a rose can be coloured by (size bins left out).

    A size-resolved dataset offers its total concentration on every
    distribution basis instead of the bare ``Total_conc``: "Number
    concentration" (dN), "Mass concentration" (dM), "Surface area
    concentration" (dS) and "Volume concentration" (dV), as the Overlay tab
    names them. See :func:`resolve_parameter`.
    """
    cols = list(obj.data.select_dtypes(exclude="bool").columns)
    extra = getattr(obj, "extra_data", None)
    if extra is not None and not extra.empty:
        cols += [c for c in extra.select_dtypes(exclude="bool").columns]
    skip = set(getattr(obj, "_sizebin_headers", []) or [])
    skip |= set(getattr(obj, "activities", []))
    skip |= {"W_direction"}
    out = []
    for c in cols:
        if c not in skip and c not in out:
            out.append(c)
    if "Total_conc" in out:
        out.remove("Total_conc")
        if helpers.is_2d(obj):
            return list(BASIS_QUANTITY.values()) + out
        out.insert(0, "Total_conc")
    return out


def resolve_parameter(project, ds, parameter: str):
    """The object and column a rose reads for ``parameter`` of ``ds``.

    A basis quantity ("Mass concentration", …) is the ``Total_conc`` of the
    dataset converted to that basis (from the project's shared conversion
    cache, read-only); anything else is read from the dataset as loaded.

    Returns:
        tuple: ``(object, column name)``.
    """
    basis = QUANTITY_BASIS.get(parameter)
    if basis is None:
        return ds.obj, parameter
    view, _unit = project.derived.converted(ds, basis)
    return view, "Total_conc"


class WindRoseTab(_PlotTab):
    """Polar wind rose of a parameter against a weather station's wind."""

    export_tag = "windrose"
    #: Polar axes: the shared cursor-zoom / pan of the time-series tabs does
    #: not apply.
    interactive_nav = False

    def __init__(self, main):
        """Build the dataset/parameter selectors, rose options and the plot."""
        super().__init__(main, nrows=1)

        self.wind_combo = QtWidgets.QComboBox()
        self.wind_combo.setToolTip("Weather-station dataset supplying the wind.")
        self.data_combo = QtWidgets.QComboBox()
        self.data_combo.setToolTip("Dataset whose parameter colours the rose.")
        self.param_combo = QtWidgets.QComboBox()
        self.param_combo.setToolTip(
            "Parameter averaged in each cell (e.g. a total concentration)."
        )
        self.activity = QtWidgets.QComboBox()
        self.activity.setToolTip("Restrict the rose to one activity's periods.")
        self.mode = QtWidgets.QComboBox()
        for label, _ in _MODES:
            self.mode.addItem(label)
        self.mode.setToolTip(
            "Standard: radius = wind speed. Inverse: radius = how far the air "
            "travelled in the travel time, so a hot cell points to where the "
            "source is, upwind of the station."
        )
        for label, widget in (
            ("Wind:", self.wind_combo),
            ("Colour by:", self.data_combo),
            (None, self.param_combo),
            ("Activity:", self.activity),
            ("Rose:", self.mode),
        ):
            if label:
                self.controls.addWidget(QtWidgets.QLabel(label))
            self.controls.addWidget(widget)
        self.controls.addStretch(1)
        self.controls.addWidget(self.save_btn)

        # Second row: the rose's resolution and the inverse rose's settings.
        opts = ControlsFlow()  # wraps onto more lines in a narrow window
        self.sectors = QtWidgets.QComboBox()
        self.sectors.addItems([str(n) for n in _SECTORS])
        self.sectors.setToolTip("Number of wind-direction sectors.")
        self.rings = QtWidgets.QSpinBox()
        self.rings.setRange(3, 50)
        self.rings.setValue(15)
        self.rings.setToolTip("Number of rings (wind-speed or distance bins).")
        self.log_r = QtWidgets.QCheckBox("Log radius")
        self.log_r.setToolTip("Space the rings logarithmically (spreads out calm).")
        self.min_obs = QtWidgets.QSpinBox()
        self.min_obs.setRange(1, 1000)
        self.min_obs.setValue(3)
        self.min_obs.setToolTip(
            "Cells with fewer paired observations are left blank, rather than "
            "shown as the mean of one or two values."
        )
        self.step = QtWidgets.QComboBox()
        self.step.addItems(_STEPS)
        self.step.setToolTip(
            "Common time step the wind and the parameter are averaged onto "
            "before pairing. Defaults to the weather station's own step."
        )
        self.travel = QtWidgets.QSpinBox()
        self.travel.setRange(10, 86400)
        self.travel.setSingleStep(60)
        self.travel.setValue(300)
        self.travel.setSuffix(" s")
        self.travel.setToolTip(
            "Inverse rose: how long ago the air passed the source. The radius "
            "is this time × the wind speed."
        )
        self.max_dist = QtWidgets.QSpinBox()
        self.max_dist.setRange(0, 1_000_000)
        self.max_dist.setSingleStep(100)
        self.max_dist.setSuffix(" m")
        self.max_dist.setSpecialValueText("auto")
        self.max_dist.setToolTip("Inverse rose: outer radius shown (auto = all).")
        self._inverse_widgets = []
        for label, widget in (
            ("Sectors:", self.sectors),
            ("Rings:", self.rings),
            (None, self.log_r),
            ("Min. obs.:", self.min_obs),
            ("Averaging:", self.step),
            ("Travel time:", self.travel),
            ("Max distance:", self.max_dist),
        ):
            if label:
                lab = QtWidgets.QLabel(label)
                opts.addWidget(lab)
                if widget in (self.travel, self.max_dist):
                    self._inverse_widgets.append(lab)
            opts.addWidget(widget)
            if widget in (self.travel, self.max_dist):
                self._inverse_widgets.append(widget)
        opts.addStretch(1)
        self._layout.insertLayout(self._layout.indexOf(self.toolbar), opts)

        self._step_for: dict = {}  # wind dataset id -> step chosen for it
        for combo in (self.wind_combo, self.data_combo):
            combo.currentIndexChanged.connect(self._on_dataset_change)
        for combo in (self.param_combo, self.activity, self.mode, self.sectors):
            combo.currentIndexChanged.connect(self._draw)
        self.step.currentIndexChanged.connect(self._on_step_change)
        for spin in (self.rings, self.min_obs, self.travel, self.max_dist):
            spin.editingFinished.connect(self._draw)
        self.log_r.stateChanged.connect(self._draw)
        self.mode.currentIndexChanged.connect(self._sync_mode)
        self._sync_mode()

    # -- selectors ------------------------------------------------------------
    def _datasets(self):
        return list(self.main.project.datasets)

    def _dataset(self, ds_id):
        return self.main.project.get(ds_id)

    @staticmethod
    def _fill(combo, items, prefer=None) -> None:
        """Fill ``combo`` with ``(label, id)`` items, keeping the selection."""
        combo.blockSignals(True)
        prev = combo.currentData()
        combo.clear()
        for label, data in items:
            combo.addItem(label, data)
        idx = combo.findData(prev)
        if idx < 0 and prefer is not None:
            idx = combo.findData(prefer)
        combo.setCurrentIndex(max(idx, 0))
        combo.blockSignals(False)

    def _sync_selectors(self) -> None:
        """Repopulate the dataset, parameter and activity selectors."""
        datasets = self._datasets()
        winds = [ds for ds in datasets if has_wind(ds.obj)]
        self._fill(self.wind_combo, [(ds.label, ds.id) for ds in winds])
        # Colour by a particle dataset by default; the station itself otherwise.
        others = [ds for ds in datasets if not has_wind(ds.obj)]
        prefer = (others or winds or [None])[0]
        self._fill(
            self.data_combo,
            [(ds.label, ds.id) for ds in datasets],
            prefer=None if prefer is None else prefer.id,
        )
        self._sync_params()
        repopulate_combo(
            self.activity, ["All data"] + self.main.project.user_activities()
        )
        self._sync_step()

    def _sync_params(self) -> None:
        ds = self._dataset(self.data_combo.currentData())
        params = colour_parameters(ds.obj) if ds is not None else []
        self.param_combo.blockSignals(True)
        prev = self.param_combo.currentText()
        self.param_combo.clear()
        self.param_combo.addItems(params)
        idx = self.param_combo.findText(prev)
        if (
            idx < 0
            and params
            and params[0] not in ("Total_conc", "Number concentration")
        ):
            idx = self.param_combo.findText("PM2.5")
        self.param_combo.setCurrentIndex(max(idx, 0))
        self.param_combo.blockSignals(False)

    def _sync_step(self) -> None:
        """Default the averaging step to the wind dataset's own step."""
        ds = self._dataset(self.wind_combo.currentData())
        if ds is None:
            return
        step = self._step_for.get(ds.id) or native_step(ds.obj)
        self.step.blockSignals(True)
        self.step.setCurrentText(step)
        self.step.blockSignals(False)

    def _on_dataset_change(self, *_a) -> None:
        self._sync_params()
        self._sync_step()
        self._draw()

    def _on_step_change(self, *_a) -> None:
        ds = self._dataset(self.wind_combo.currentData())
        if ds is not None:
            self._step_for[ds.id] = self.step.currentText()
        self._draw()

    def _sync_mode(self, *_a) -> None:
        inverse = _MODES[self.mode.currentIndex()][1]
        for w in self._inverse_widgets:
            w.setVisible(inverse)

    # -- drawing --------------------------------------------------------------
    def refresh(self) -> None:
        """Re-sync the selectors and redraw the rose."""
        self._sync_selectors()
        self._draw()

    def _draw(self, *_a) -> None:
        try:
            self._draw_rose()
        except ValueError as exc:
            self._show_message(str(exc))
        except Exception:
            self._show_message(
                "Could not draw the wind rose:\n" + traceback.format_exc(limit=1)
            )
        self.canvas.draw_idle()

    def _draw_rose(self) -> None:
        wind = self._dataset(self.wind_combo.currentData())
        data = self._dataset(self.data_combo.currentData())
        if wind is None:
            raise ValueError(
                "Load a weather-station dataset with wind direction and wind "
                "speed (W_direction, W_speed) to draw a wind rose."
            )
        parameter = self.param_combo.currentText()
        if data is None or not parameter:
            raise ValueError("Pick a dataset and a parameter to colour the rose by.")
        inverse = _MODES[self.mode.currentIndex()][1]
        data_obj, column = resolve_parameter(self.main.project, data, parameter)
        kwargs = dict(
            parameter=column,
            wind_resolution=(int(self.sectors.currentText()), self.rings.value()),
            rebin_freq=self.step.currentText(),
            activity=self.activity.currentText() or "All data",
            min_observations=self.min_obs.value(),
        )
        self.figure.clear()
        ax = self.figure.add_subplot(111, projection="polar")
        with contextlib.redirect_stdout(io.StringIO()):
            if inverse:
                wind_rose_inv(
                    wind.obj,
                    data_obj,
                    dist_log=self.log_r.isChecked(),
                    travel_time=self.travel.value(),
                    distance=self.max_dist.value() or None,
                    ax_in=ax,
                    **kwargs,
                )
            else:
                wind_rose(
                    wind.obj,
                    data_obj,
                    speed_log=self.log_r.isChecked(),
                    ax_in=ax,
                    **kwargs,
                )
        ax = next(a for a in self.figure.axes if a.name == "polar")
        ax.title.set_fontsize(_TITLE_PT)
        for text in ax.texts:
            text.set_fontsize(_NOTE_PT)
        ax.tick_params(labelsize=_NOTE_PT)
