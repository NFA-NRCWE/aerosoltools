"""Main application window for the aerosoltools GUI."""

from __future__ import annotations

import inspect
import os
import traceback
import warnings
from typing import List, Optional

import pandas as pd

from ...aerosol3d import Aerosol3d
from ...environmental import Environmental1D
from ...intercomparison import combine_measurements, combine_size_ranges
from ...loaders.dev_weather import read_devlabs_header
from ..logic import attention, helpers
from ..logic.adjustments import AdjustmentsBox
from ..logic.loaders import (
    LOADERS,
    UnrecognizedInstrumentError,
    require_identified_instrument,
)
from ..qt import QtCore, QtGui, QtWidgets
from ..state.project import Dataset, Project
from ..state.projectio import load_project, project_fingerprint, save_project
from ..tabs import (
    AeroOpticalTab,
    ComparisonPSDTab,
    CorrelationTab,
    DecayTab,
    DepositionTab,
    HeatmapTab,
    MetadataTab,
    OverlayTab,
    PMBandsTab,
    RawDataTab,
    SinglePSDTab,
    SummaryTab,
    TimeSeriesTab,
    WindRoseTab,
)
from ..tabs.windrose import has_wind
from ..view import theme
from ..view.assets import icon_path
from ..view.numbers import use_decimal_point
from ..view.widgets import (
    CombineInstrumentsDialog,
    JoinDatasetsDialog,
    KeyboardShortcutsDialog,
    TwoRowTabs,
)
from .exposure_limits_dialog import ExposureLimitsDialog
from .sidebar import DatasetSidebar


def _one_path_per_devlabs_station(paths) -> list:
    """Drop all but the first DevLabs export per folder and station.

    Opening one DevLabs export loads every export of its station in that
    folder, so selecting several of them must not load the campaign again for
    each one. Other files pass through unchanged, in order.
    """
    seen: set = set()
    out = []
    for path in paths:
        head = read_devlabs_header(path)
        if head is not None:
            key = (os.path.dirname(os.path.abspath(path)), head[1])
            if key in seen:
                continue
            seen.add(key)
        out.append(path)
    return out


class MainWindow(QtWidgets.QMainWindow):
    """Top-level window: a datasets sidebar and the data tabs.

    Datasets are added/removed/reloaded from the sidebar; particle density lives
    on the Metadata tab; the distribution basis stays number (dN) throughout and
    is converted per-plot for display/export only — so there is no top control
    bar.
    """

    def __init__(self, path: Optional[str] = None, instrument: Optional[str] = None):
        """Build the window and optionally load a file on startup.

        Args:
            path: Optional data file to open immediately.
            instrument: Optional loader name; guessed from the file name when None.
        """
        # Decimal point in every number box, whatever the system locale (#44).
        use_decimal_point()
        super().__init__()
        self.setWindowTitle("aerosoltools viewer[*]")
        self.fit_to_screen()
        _icon = icon_path()
        if _icon:
            self.setWindowIcon(QtGui.QIcon(_icon))

        # The project owns the loaded datasets and the shared task registry.
        self.project = Project()
        self._project_path: Optional[str] = None  # folder of the saved project
        self._theme: str = theme.current_mode()
        self._tabs: List = []
        # Signature ("1d"/"2d") of the tab set currently built, so switching the
        # active dataset only rebuilds tabs when the data shape actually changes.
        self._tab_sig: Optional[str] = None
        # Which axis of a correlated APS (Aerosol3d) the tabs currently show:
        # "aerodynamic" (default) or "optical".
        self._active_axis: str = "aerodynamic"
        # When True, plot tabs autoscale on the next refresh; when False they
        # preserve the user's current zoom/pan (e.g. after marking a task).
        self._reset_view: bool = True

        self._build_ui()
        self.setAcceptDrops(True)  # drag-and-drop data files onto the window
        # Unsaved-change tracking: the fingerprint at the last save/open/new is
        # compared with the current one; a "*" in the title shows the
        # difference, and closing asks to save it (GitHub #44).
        self._saved_fingerprint = project_fingerprint(self.project)
        self._dirty_timer = QtCore.QTimer(self)
        self._dirty_timer.setInterval(1500)
        self._dirty_timer.timeout.connect(self._update_title)
        self._dirty_timer.start()

        if path:
            self.load_file(path, instrument)

    # -- active-dataset views ---------------------------------------------
    # The single-view tabs read these (unchanged) attributes; they now resolve
    # to whichever dataset is active in the sidebar.
    @property
    def obj(self):
        """Active dataset's aerosol object for the current axis, or None.

        For a correlated APS (:class:`Aerosol3d`) the "Show axis" selector
        chooses whether the tabs see the aerodynamic (default) or the optical
        distribution; both are plain 2D objects, so every 2D tab works on
        either. Structural edits still go through :attr:`active_obj` (the
        parent), which keeps both axes in sync.
        """
        ds = self.project.active
        if ds is None:
            return None
        o = ds.obj
        axis = getattr(self, "_active_axis", "aerodynamic")
        if axis == "optical" and isinstance(o, Aerosol3d) and o.is_correlated:
            return o.axis_view("optical")
        return o

    @property
    def active_obj(self):
        """The active dataset's *parent* object (the aerodynamic axis for 3D).

        Structural operations (crop / rebin / smooth / activities) target this
        so a 3D dataset's two axes stay aligned via ``Aerosol3d``'s time-op
        overrides.
        """
        ds = self.project.active
        return ds.obj if ds is not None else None

    @property
    def source_path(self) -> Optional[str]:
        """Active dataset's source file path, or None."""
        ds = self.project.active
        return ds.source_path if ds is not None else None

    @property
    def source_instrument(self) -> Optional[str]:
        """Active dataset's instrument key, or None."""
        ds = self.project.active
        return ds.instrument_key if ds is not None else None

    # -- drag & drop -------------------------------------------------------
    def dragEnterEvent(self, event) -> None:  # noqa: N802 (Qt override)
        """Accept a drag only when it carries local file paths."""
        mime = event.mimeData()
        if mime.hasUrls() and any(u.isLocalFile() for u in mime.urls()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802 (Qt override)
        """Load files dropped onto the window (each guessed from its name)."""
        paths = [
            u.toLocalFile()
            for u in event.mimeData().urls()
            if u.isLocalFile() and os.path.isfile(u.toLocalFile())
        ]
        if paths:
            event.acceptProposedAction()
            self.load_files(paths)

    # -- UI construction ---------------------------------------------------
    def _build_ui(self) -> None:
        """Assemble the menu, sidebar, top bar, tabs and status bar."""
        self._build_menu()
        self._build_sidebar()

        central = QtWidgets.QWidget()
        central.setObjectName("Central")
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(14, 14, 14, 10)
        layout.setSpacing(12)

        # The crop / resample / smooth / time-shift controls are built here but
        # *not* added to the main layout: the Time series tab embeds them, so
        # processing always happens where the data is visible.
        self.adjust_box = AdjustmentsBox(self)

        # Datasets are added via the sidebar; density lives on the Metadata tab;
        # dtype is dN throughout and converted per-plot for display only — so no
        # top control bar is needed. Tabs fill the window.
        # Two rows of tabs (dataset-specific on top, project/comparison on the
        # bottom) so every pane fits without the scroll arrows.
        self.tabs = TwoRowTabs()
        layout.addWidget(self.tabs, stretch=1)

        # Wrap the central content in a scroll area, so when a pane is too small
        # to fit, a scrollbar appears instead of enforcing a hard minimum size
        # (which would block the datasets splitter from being dragged).
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName("CentralScroll")
        scroll.setWidget(central)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setCentralWidget(scroll)

        # File / dataset info lives in the status bar at the bottom.
        self.info = QtWidgets.QLabel("No data loaded. Use 'Add file…' to begin.")
        self.statusBar().addWidget(self.info)

        self.adjust_box.set_enabled(False)

    # -- window size --------------------------------------------------------
    #: Share of the screen's free area the window opens at, before the user
    #: has resized it (later sessions restore the last size; see launch()).
    SCREEN_SHARE = 0.9

    def fit_to_screen(self) -> None:
        """Size the window to the screen it opens on, centred.

        Uses :attr:`SCREEN_SHARE` of the screen's available area (the desktop
        minus the taskbar), so it fits any screen instead of a fixed size.
        """
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is None:  # pragma: no cover - no display at all
            self.resize(1340, 860)
            return
        free = screen.availableGeometry()
        width = int(free.width() * self.SCREEN_SHARE)
        height = int(free.height() * self.SCREEN_SHARE)
        self.resize(width, height)
        self.move(
            free.x() + (free.width() - width) // 2,
            free.y() + (free.height() - height) // 2,
        )

    def restore_window_state(self, settings) -> bool:
        """Restore the size, position and panel layout of the last session.

        Args:
            settings: A ``QSettings`` holding ``window/geometry`` and
                ``window/state`` from :meth:`save_window_state`.

        Returns:
            bool: True if a saved geometry was restored.
        """
        geometry = settings.value("window/geometry")
        state = settings.value("window/state")
        restored = bool(geometry) and self.restoreGeometry(geometry)
        if state:
            self.restoreState(state)
        return bool(restored)

    def save_window_state(self, settings) -> None:
        """Remember the size, position (maximised or not) and panel layout."""
        settings.setValue("window/geometry", self.saveGeometry())
        settings.setValue("window/state", self.saveState())

    def _build_sidebar(self) -> None:
        """Build the detachable left-hand datasets panel."""
        self.sidebar = DatasetSidebar()
        self.sidebar.add_requested.connect(self._open_dialog)
        self.sidebar.dataset_selected.connect(self.set_active_dataset)
        self.sidebar.remove_requested.connect(self._remove_dataset)
        self.sidebar.rename_requested.connect(self._rename_dataset)
        self.sidebar.reload_requested.connect(self._reload_dataset)
        self.sidebar.join_requested.connect(self._join_same_instrument)
        self.sidebar.combine_ns_ops_requested.connect(self._combine_ns_ops)
        self.sidebar.color_requested.connect(self._set_dataset_color)
        self.sidebar.order_changed.connect(self._reorder_datasets)
        self.sidebar.attention_goto.connect(self._attention_goto)
        self.sidebar.attention_dismiss.connect(self._attention_dismiss)

        # Scroll the sidebar when the dock is dragged too narrow, instead of
        # enforcing a minimum width (which would freeze the splitter).
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(self.sidebar)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)

        dock = QtWidgets.QDockWidget("Datasets", self)
        dock.setObjectName("DatasetsDock")
        dock.setWidget(scroll)
        # Detachable (float / re-dock) but not closable, so it cannot be lost.
        dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetFloatable
        )
        dock.setAllowedAreas(
            QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea
        )
        # A small floor so the dock can be dragged narrow (scrollbar appears)
        # but never collapses to an ungrabbable sliver.
        dock.setMinimumWidth(80)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, dock)
        # Open wide enough to show the sidebar's content fully (its buttons set
        # its natural width) plus room for the vertical scrollbar, so there is no
        # horizontal scrollbar on startup. Adapts to the runtime font size.
        default_w = min(320, max(240, self.sidebar.sizeHint().width() + 28))
        self.resizeDocks([dock], [default_w], QtCore.Qt.Horizontal)
        self.datasets_dock = dock

    def _build_menu(self) -> None:
        """Build the top menu bar (File / View / Help) with shortcuts + tooltips.

        Every shortcut-bearing action is created through :meth:`_menu_action`,
        which records the binding in ``self._shortcut_help`` so the Help →
        Keyboard shortcuts dialog stays in sync with the real menu.
        """
        # (keys, description) pairs collected as shortcuts are assigned, used to
        # populate the Keyboard-shortcuts help dialog.
        self._shortcut_help: List[tuple] = []
        mb = self.menuBar()

        file_menu = mb.addMenu("&File")
        file_menu.setToolTipsVisible(True)
        self._menu_action(
            file_menu,
            "New project",
            self._new_project,
            "Ctrl+N",
            "Discard the current project and start an empty one.",
        )
        self._menu_action(
            file_menu,
            "Open project…",
            self._open_project,
            "Ctrl+Shift+O",
            "Open a previously saved project folder.",
        )
        file_menu.addSeparator()
        self._menu_action(
            file_menu,
            "Save project",
            self._save_project,
            "Ctrl+S",
            "Save the project to its folder (prompts for one the first time).",
        )
        self._menu_action(
            file_menu,
            "Save project as…",
            self._save_project_as,
            "Ctrl+Shift+S",
            "Save the project to a new folder.",
        )
        file_menu.addSeparator()
        self._menu_action(
            file_menu,
            "Import data…",
            self._open_dialog,
            "Ctrl+O",
            "Import one or more instrument data files as datasets.",
        )
        file_menu.addSeparator()
        self._menu_action(
            file_menu, "Exit", self.close, "Ctrl+Q", "Quit the application."
        )

        view_menu = mb.addMenu("&View")
        view_menu.setToolTipsVisible(True)
        theme_menu = view_menu.addMenu("Theme")
        self._theme_group = QtWidgets.QActionGroup(self)
        for label, mode in (("Dark", "dark"), ("Light", "light")):
            act = QtWidgets.QAction(label, self, checkable=True)
            act.setChecked(mode == self._theme)
            act.triggered.connect(lambda _c, m=mode: self.set_theme(m))
            self._theme_group.addAction(act)
            theme_menu.addAction(act)
        view_menu.addSeparator()
        self._dock_action = QtWidgets.QAction(
            "Datasets panel", self, checkable=True, checked=True
        )
        self._dock_action.setShortcut(QtGui.QKeySequence("Ctrl+D"))
        self._dock_action.setToolTip("Show or hide the datasets sidebar.")
        self._dock_action.triggered.connect(lambda c: self.datasets_dock.setVisible(c))
        view_menu.addAction(self._dock_action)
        self._shortcut_help.append(("Ctrl+D", "Show / hide the datasets panel"))

        tools_menu = mb.addMenu("&Tools")
        tools_menu.setToolTipsVisible(True)
        self._menu_action(
            tools_menu,
            "Occupational exposure limits…",
            self._show_exposure_limits,
            tip="Browse the Danish exposure limits for dust used by the Summary "
            "and threshold pickers, and check Retsinformation for a newer order.",
        )

        help_menu = mb.addMenu("&Help")
        help_menu.setToolTipsVisible(True)
        self._menu_action(
            help_menu,
            "Keyboard shortcuts",
            self._show_shortcuts,
            "F1",
            "List the available keyboard shortcuts.",
        )
        help_menu.addAction("About", self._about)

    def _menu_action(self, menu, label, handler, shortcut=None, tip=None):
        """Add an action to ``menu``, wiring an optional shortcut and tooltip.

        Args:
            menu: The :class:`QtWidgets.QMenu` to add the action to.
            label: Action text.
            handler: Slot called when the action triggers.
            shortcut: Optional shortcut string (e.g. ``"Ctrl+O"``). When given it
                is also recorded in ``self._shortcut_help`` for the help dialog.
            tip: Optional tooltip / status-tip text.

        Returns:
            QtWidgets.QAction: The created action.
        """
        act = menu.addAction(label, handler)
        if shortcut:
            act.setShortcut(QtGui.QKeySequence(shortcut))
            self._shortcut_help.append((shortcut, label.rstrip("…")))
        if tip:
            act.setToolTip(tip)
            act.setStatusTip(tip)
        return act

    def _show_exposure_limits(self) -> None:
        """Browse the exposure-limit list; refresh the tabs if a newer one was saved."""
        dlg = ExposureLimitsDialog(self)
        dlg.exec_()
        if dlg.changed:
            self.refresh_all(reset_view=False)

    def _show_shortcuts(self) -> None:
        """Open the read-only keyboard-shortcuts reference dialog."""
        KeyboardShortcutsDialog(self, self._shortcut_help).exec_()

    def _about(self) -> None:
        """Show the small 'About' message box."""
        QtWidgets.QMessageBox.about(
            self,
            "About aerosoltools viewer",
            "aerosoltools viewer\n\nInteractive viewer for aerosol instrument "
            "data.\nLoad multiple datasets, mark shared tasks, and explore.",
        )

    # -- loading -----------------------------------------------------------
    def _open_dialog(self) -> None:
        """Prompt for one or more data files and import them as datasets.

        Uses a multi-select file dialog so several files can be imported in one
        step; each file's instrument is guessed individually from its name.
        """
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Import aerosol data file(s)",
            "",
            "Data files (*.txt *.csv *.dat *.xlsx *.xls);;All files (*)",
        )
        if paths:
            self.load_files(paths)

    def _reload_dataset(self, ds_id: int) -> None:
        """Reload a specific dataset (from the sidebar) after making it active."""
        self.project.set_active(ds_id)
        self._refresh_sidebar()
        self._reload()

    def _reload(self) -> None:
        """Reload the active dataset's file in place (keeps shared activities)."""
        ds = self.project.active
        if ds is None or not ds.source_path:
            return
        obj, instrument = self._load_obj(ds.source_path, ds.instrument_key)
        if obj is None:
            return
        if isinstance(obj, list):
            # Multi-component file (e.g. Ranger): keep the object whose measured
            # component matches this dataset, falling back to the first.
            current = getattr(ds.obj, "metadata", {}).get("measurement")
            obj = next(
                (o for o in obj if o.metadata.get("measurement") == current),
                obj[0],
            )
        ds.obj = obj
        ds.instrument_key = instrument
        # Re-project the shared project activities onto the freshly loaded data.
        self.project._apply_activities(ds)
        self.adjust_box.sync_crop_fields()
        self._build_tabs()
        self.refresh_all(reset_view=True)
        self._refresh_sidebar()

    def _load_obj(self, path: str, instrument: Optional[str] = None):
        """Resolve a loader and load ``path``; return ``(obj, instrument)``.

        Returns ``(None, None)`` (after showing a message) if the instrument is
        unknown or the file fails to load.
        """
        if instrument is None:
            try:
                instrument = require_identified_instrument(path)
            except UnrecognizedInstrumentError:
                # Auto-detection failed — let the user pick a loader manually
                # (this replaces the old top-bar instrument combo).
                names = list(LOADERS.keys())
                choice, ok = QtWidgets.QInputDialog.getItem(
                    self,
                    "Choose instrument",
                    f"Could not identify the instrument for:\n"
                    f"{os.path.basename(path)}\n\nPick the loader to use:",
                    names,
                    editable=False,
                )
                if not ok:
                    return None, None
                instrument = choice

        if instrument not in LOADERS:
            QtWidgets.QMessageBox.warning(
                self, "Unknown instrument", f"No loader registered for '{instrument}'."
            )
            return None, None

        loader = LOADERS[instrument]
        # Include auxiliary channels when the loader supports it, so the
        # "Extra data" view and extra series are populated.
        kwargs = {}
        if "extra_data" in inspect.signature(loader).parameters:
            kwargs["extra_data"] = True
        # Warnings the loader raises (e.g. an ELPI density other than 1) are kept
        # for the dataset's attention marker rather than lost in the console.
        self._load_warnings = []
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                obj = loader(path, **kwargs)
            for w in caught:
                text = str(w.message)
                if issubclass(w.category, (UserWarning, RuntimeWarning)) and (
                    text not in self._load_warnings
                ):
                    self._load_warnings.append(text)
        except Exception:
            QtWidgets.QMessageBox.critical(
                self,
                "Failed to load file",
                f"Could not load:\n{path}\n\nas '{instrument}'.\n\n"
                + traceback.format_exc(limit=2),
            )
            return None, None
        return obj, instrument

    def _ingest_file(self, path: str, instrument: Optional[str] = None):
        """Load one file into one or more new datasets *without* touching the UI.

        A loader normally returns a single aerosol object, but some (e.g. the
        Ranger, whose files can interleave several measurement heads) return a
        list of objects. Each object becomes its own dataset.

        Args:
            path: File to load.
            instrument: Loader name, or None to guess from the file name.

        Returns:
            list[Dataset]: The datasets added (empty if loading failed).
        """
        obj, instrument = self._load_obj(path, instrument)
        if obj is None:
            return []

        objs = obj if isinstance(obj, list) else [obj]
        stem = os.path.splitext(os.path.basename(path))[0]
        added: list = []
        for one in objs:
            # When a single file yields multiple objects, disambiguate their
            # labels with the measured component (e.g. "... - Cl₂").
            label = None
            if len(objs) > 1:
                measure = getattr(one, "metadata", {}).get("measurement")
                label = f"{stem} - {measure}" if measure else None
            elif instrument == "DevLabs":
                # One export stands for the whole campaign: name the station.
                station = getattr(one, "metadata", {}).get("serial_number")
                label = f"DevLabs {station}" if station else None
            ds = Dataset(
                obj=one,
                source_path=path,
                instrument_key=instrument,
                label=label,
            )
            ds.load_warnings = list(getattr(self, "_load_warnings", []))
            self.project.add_dataset(ds)
            added.append(ds)
        return added

    def _finalize_after_load(self) -> None:
        """Refresh window state after one or more datasets were added."""
        self.adjust_box.set_enabled(True)
        self.adjust_box.sync_crop_fields()
        self._build_tabs()
        self.refresh_all(reset_view=True)
        self._refresh_sidebar()

    def load_file(self, path: str, instrument: Optional[str] = None) -> None:
        """Load ``path`` as one or more datasets, make one active, rebuild tabs."""
        added = self._ingest_file(path, instrument)
        if not added:
            return
        self.project.set_active(added[-1].id)
        self._finalize_after_load()

    def load_files(self, paths, instrument: Optional[str] = None) -> None:
        """Import several files at once, refreshing the UI only once at the end.

        Args:
            paths: Iterable of file paths to import.
            instrument: Optional loader name to force for *every* file. When None
                (the usual case), each file's instrument is guessed from its name,
                falling back to the instrument selector.
        """
        last = None
        for path in _one_path_per_devlabs_station(paths):
            # If an instrument was explicitly provided, force that loader.
            # Otherwise, let _load_obj identify the file by:
            # content sniffer -> filename convention -> user-facing error.
            added = self._ingest_file(path, instrument)
            if added:
                last = added[-1]
        if last is None:  # every file failed to load
            return
        self.project.set_active(last.id)
        self._finalize_after_load()

    # -- dataset / sidebar management --------------------------------------
    def set_active_dataset(self, ds_id: int) -> None:
        """Switch which dataset the single-view tabs follow."""
        if ds_id == self.project.active_id or self.project.get(ds_id) is None:
            return
        self.project.set_active(ds_id)
        self._active_axis = "aerodynamic"  # start each dataset on its primary axis
        self.adjust_box.sync_crop_fields()
        self._ensure_tabs()
        self.refresh_all(reset_view=True)
        self._refresh_sidebar()

    def _remove_dataset(self, ds_id: int) -> None:
        """Remove a dataset, tearing the tabs down if it was the last one."""
        self.project.remove_dataset(ds_id)
        if self.project.active is None:
            # Nothing left: detach the shared controls before clearing the tabs
            # (otherwise they would be destroyed with the old Time series tab).
            self.adjust_box.setParent(None)
            self.tabs.clear()
            self._tabs = []
            self._tab_sig = None
            self.adjust_box.set_enabled(False)
            self.info.setText("No data loaded. Use 'Add file…' to begin.")
        else:
            self.adjust_box.sync_crop_fields()
            self._build_tabs()
            self.refresh_all(reset_view=True)
        self._refresh_sidebar()

    def _rename_dataset(self, ds_id: int) -> None:
        """Prompt for and apply a new label for a dataset."""
        ds = self.project.get(ds_id)
        if ds is None:
            return
        name, ok = QtWidgets.QInputDialog.getText(
            self, "Rename dataset", "Dataset name:", text=ds.label
        )
        if ok and name.strip():
            ds.label = name.strip()
            self._refresh_sidebar()
            self._sync_header()

    def _set_dataset_color(self, ds_id: int) -> None:
        """Prompt for and apply a plot colour for a dataset (used across plots)."""
        ds = self.project.get(ds_id)
        if ds is None:
            return
        initial = QtGui.QColor(ds.color) if ds.color else QtGui.QColor("#1f77b4")
        color = QtWidgets.QColorDialog.getColor(
            initial, self, f"Plot colour — {ds.label}"
        )
        if not color.isValid():
            return
        ds.color = color.name()
        self.refresh_all(reset_view=False)
        self._refresh_sidebar()

    def _add_derived_dataset(
        self,
        obj,
        instrument_key: str,
        label: str,
        remove_ids=(),
        source_files=(),
        sources=(),
        notes=(),
    ) -> Dataset:
        """Add a combined/derived dataset, optionally replacing some sources.

        Args:
            obj: The derived aerosol object.
            instrument_key: Instrument key for the result.
            label: Display label.
            remove_ids: Dataset ids to remove (e.g. the originals a join replaces).
            source_files: Raw files behind the result (its constituents' files),
                recorded so 'Save project' still archives them even though the
                derived dataset itself has no single source file.
            sources: The datasets it was made from: their open attention items
                carry over (GitHub #45).
            notes: Attention notes about how it was made (e.g. a join of
                recordings whose settings differ).

        Returns:
            Dataset: The newly added dataset.
        """
        for rid in remove_ids:
            d = self.project.get(rid)
            if d is not None:
                self.project.datasets.remove(d)
        ds = Dataset(
            obj=obj, source_path=None, instrument_key=instrument_key, label=label
        )
        # De-duplicate while preserving order so the raw archive has each file once.
        ds.contributing_files = list(dict.fromkeys(source_files))
        attention.inherit(ds, sources)
        ds.notes = list(dict.fromkeys([*ds.notes, *notes]))
        self.project.datasets.append(ds)
        self.project._apply_activities(ds)  # project the shared tasks onto it
        self.project.assign_color(ds)  # give it a stable plot colour
        self.project.active_id = ds.id
        self.adjust_box.set_enabled(True)
        self.adjust_box.sync_crop_fields()
        self._build_tabs()
        self.refresh_all(reset_view=True)
        self._refresh_sidebar()
        return ds

    def copy_window(self, ds_id: int, start, end, label: str) -> None:
        """Copy a time window out of a dataset into a new dataset (original kept).

        The window ``[start, end]`` is copied (with all metadata) into a new
        dataset that inherits the source's in-scope activities. The original is
        left unchanged.

        Args:
            ds_id: Source dataset id.
            start: Window start (inclusive).
            end: Window end (inclusive).
            label: Name for the new dataset.
        """
        ds = self.project.get(ds_id)
        if ds is None:
            return
        try:
            piece = ds.obj.timecrop(start, end, inplace=False, focus=True)
        except Exception:
            QtWidgets.QMessageBox.critical(
                self, "Copy failed", traceback.format_exc(limit=2)
            )
            return
        if piece is None or piece.data.shape[0] == 0:
            QtWidgets.QMessageBox.information(
                self,
                "Nothing to copy",
                "The selected time window contains no samples in this dataset.",
            )
            return
        new = self._add_derived_dataset(
            piece,
            ds.instrument_key,
            label,
            source_files=ds.contributing_files,
            sources=[ds],
        )
        self._inherit_activity_scopes(ds.id, new.id)

    def split_dataset(self, ds_id: int, start, end) -> None:
        """Split a dataset at a dragged window into contiguous new datasets.

        Partitions the dataset into up to three pieces — the data before the
        window, the window itself, and the data after it — and replaces the
        original with the non-empty pieces. A window in the middle yields three
        datasets; a window touching an end yields two. Each piece inherits the
        original's in-scope activities.

        Args:
            ds_id: Source dataset id.
            start: Window (lower cut) start.
            end: Window (upper cut) end.
        """
        ds = self.project.get(ds_id)
        if ds is None:
            return
        # Non-overlapping partition: before is strictly earlier than the window,
        # after strictly later, so no sample lands in two pieces.
        eps = pd.Timedelta(1, "ns")
        try:
            specs = [
                (f"{ds.label} (1)", (None, start - eps)),
                (f"{ds.label} (2)", (start, end)),
                (f"{ds.label} (3)", (end + eps, None)),
            ]
            pieces = []
            for lbl, (lo, hi) in specs:
                part = ds.obj.timecrop(lo, hi, inplace=False, focus=True)
                if part is not None and part.data.shape[0] > 0:
                    pieces.append((lbl, part))
        except Exception:
            QtWidgets.QMessageBox.critical(
                self, "Split failed", traceback.format_exc(limit=2)
            )
            return
        if len(pieces) < 2:
            QtWidgets.QMessageBox.information(
                self,
                "Nothing to split",
                "The window does not divide this dataset into two or more "
                "non-empty pieces.",
            )
            return

        # Renumber the kept pieces 1..N (a window at an end drops piece 1 or 3).
        for i, (_lbl, part) in enumerate(pieces, start=1):
            new = self._add_derived_dataset(
                part,
                ds.instrument_key,
                f"{ds.label} ({i})",
                remove_ids=[ds.id] if i == 1 else (),  # drop the original once
                source_files=ds.contributing_files,
                sources=[ds],
            )
            self._inherit_activity_scopes(ds.id, new.id)
        # The original was removed by list surgery (not remove_dataset), so purge
        # its now-stale id from any activity scopes.
        for ids in self.project.activity_scopes.values():
            if ids is not None:
                ids.discard(ds.id)

    def _inherit_activity_scopes(self, src_id: int, new_id: int) -> None:
        """Add ``new_id`` to every scoped activity that includes ``src_id``.

        So a dataset produced from ``src_id`` (a copy or split piece) keeps the
        source's in-scope activities ("all-datasets" tasks already include it).
        """
        changed = False
        for ids in self.project.activity_scopes.values():
            if ids is not None and src_id in ids and new_id not in ids:
                ids.add(new_id)
                changed = True
        if changed:
            new = self.project.get(new_id)
            if new is not None:
                self.project._apply_activities(new)
                self.refresh_all(reset_view=False)

    def _join_same_instrument(self, ds_id: int) -> None:
        """Concatenate chosen datasets of the same instrument into one recording.

        Only datasets from the *same instrument type* as the clicked one are
        candidates — joining across instruments would fail, so that stays a hard
        block. A dialog pre-suggests same-serial datasets but lets the user
        override the selection (e.g. merge two units of the same OPS model, or
        drop a suggested one).
        """
        ds = self.project.get(ds_id)
        if ds is None:
            return
        candidates = [
            d for d in self.project.datasets if d.instrument_key == ds.instrument_key
        ]
        if len(candidates) < 2:
            QtWidgets.QMessageBox.information(
                self,
                "Join datasets",
                "Need at least two datasets from the same instrument to join.\n\n"
                f"Only one '{ds.instrument_key}' dataset is loaded.",
            )
            return
        dlg = JoinDatasetsDialog(self, candidates, ds)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        picked_ids = set(dlg.selected_ids())
        group = [d for d in candidates if d.id in picked_ids]
        if len(group) < 2:
            return
        try:
            # The dialog already warns about (and lets the user deliberately
            # accept) mixed serial numbers, so don't let combine_measurements
            # veto the choice on that basis.
            combined = combine_measurements(
                [d.obj for d in group], require_same_serial=False
            )
        except Exception:
            QtWidgets.QMessageBox.critical(
                self, "Join failed", traceback.format_exc(limit=2)
            )
            return
        # Carry every constituent's raw files onto the combined dataset so the
        # originals are still archived on save even though they're removed here.
        raw_files = [f for d in group for f in d.contributing_files]
        self._add_derived_dataset(
            combined,
            ds.instrument_key,
            f"{ds.instrument_key} (combined)",
            remove_ids=[d.id for d in group],
            source_files=raw_files,
            sources=group,
            notes=attention.join_notes(group),
        )

    def _combine_ns_ops(self) -> None:
        """Stitch two range-extending size instruments at a chosen crossover."""
        twod = [d for d in self.project.datasets if helpers.is_2d(d.obj)]
        if len(twod) < 2:
            QtWidgets.QMessageBox.information(
                self,
                "Combine size ranges",
                "Load at least two size-resolved (2D) datasets first "
                "(e.g. a NanoScan/FMPS and an OPS/APS).",
            )
            return
        dlg = CombineInstrumentsDialog(self, twod)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        ds_a, ds_b, crossover, match = dlg.result()
        if ds_a is ds_b:
            QtWidgets.QMessageBox.warning(
                self, "Combine size ranges", "Pick two different datasets."
            )
            return
        try:
            combined = combine_size_ranges(
                ds_a.obj, ds_b.obj, crossover=crossover, match=match
            )
        except Exception:
            QtWidgets.QMessageBox.critical(
                self, "Combine failed", traceback.format_exc(limit=2)
            )
            return
        # The originals remain useful on their own; still record their raw files
        # on the combined dataset for completeness. Name after the two *datasets*
        # actually selected (their labels) rather than their instrument types, so
        # picking different sources than the proposed defaults is reflected even
        # when they are the same kind of instrument.
        self._add_derived_dataset(
            combined,
            "Combined",
            f"{ds_a.label} + {ds_b.label} (combined)",
            source_files=ds_a.contributing_files + ds_b.contributing_files,
            sources=[ds_a, ds_b],
        )

    def _refresh_sidebar(self) -> None:
        """Mirror the datasets, the active id and their open items into the sidebar."""
        self.sidebar.set_datasets(
            self.project.datasets,
            self.project.active_id,
            attention={ds.id: attention.open_items(ds) for ds in self.project.datasets},
        )

    def _attention_goto(self, ds_id: int, target: str) -> None:
        """Open the place an attention item is addressed (GitHub #45)."""
        self.set_active_dataset(ds_id)
        if target == attention.GOTO_TIME_SHIFT:
            self.tabs.select_text(attention.GOTO_TIME_SERIES)
            self.adjust_box.shift_value.setFocus()
            self.adjust_box.shift_value.selectAll()
        else:
            self.tabs.select_text(target)

    def _attention_dismiss(self, ds_id: int, key: str) -> None:
        """Dismiss one attention item on a dataset."""
        ds = self.project.get(ds_id)
        if ds is None:
            return
        ds.dismissed.add(key)
        self._refresh_sidebar()

    def _reorder_datasets(self, ids) -> None:
        """Adopt the order the datasets were dragged into, everywhere."""
        self.project.reorder(ids)
        # Deferred (refresh_all also rebuilds the sidebar): the list is still
        # finishing the drop that emitted this.
        QtCore.QTimer.singleShot(0, lambda: self.refresh_all(reset_view=False))

    def _shape_sig(self) -> str:
        """Tab-set signature: the active dataset's shape ("1d" / "2d" / "3d",
        "env" for a weather/environmental logger), plus "+wind" while any
        dataset carries wind (which adds the Wind rose pane)."""
        if isinstance(self.active_obj, Aerosol3d) and self.active_obj.is_correlated:
            sig = "3d"
        elif self.obj is not None and helpers.is_2d(self.obj):
            sig = "2d"
        elif isinstance(self.obj, Environmental1D):
            sig = "env"
        else:
            sig = "1d"
        if any(has_wind(ds.obj) for ds in self.project.datasets):
            sig += "+wind"
        return sig

    def _ensure_tabs(self) -> None:
        """Rebuild tabs only when the active dataset's shape (1D/2D/3D) changes."""
        if self._shape_sig() != self._tab_sig:
            self._build_tabs()

    # -- project save / load ----------------------------------------------
    def _has_unsaved_changes(self) -> bool:
        """True when the project differs from its last save (or open/new)."""
        return bool(self.project.datasets) and (
            project_fingerprint(self.project) != self._saved_fingerprint
        )

    def _mark_saved(self) -> None:
        """Take the current project as the saved state."""
        self._saved_fingerprint = project_fingerprint(self.project)
        self._update_title()

    def _confirm_discard(self, action: str) -> bool:
        """Offer to save unsaved changes before ``action``; True to go ahead.

        Save / Don't save / Cancel. Choosing Save but then cancelling the
        save dialog counts as Cancel, so nothing is lost by accident.
        """
        if not self._has_unsaved_changes():
            return True
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Question)
        box.setWindowTitle("Unsaved changes")
        box.setText(f"Save the changes to the project before {action}?")
        box.setStandardButtons(
            QtWidgets.QMessageBox.Save
            | QtWidgets.QMessageBox.Discard
            | QtWidgets.QMessageBox.Cancel
        )
        box.button(QtWidgets.QMessageBox.Discard).setText("Don't save")
        box.setDefaultButton(QtWidgets.QMessageBox.Save)
        answer = box.exec_()
        if answer == QtWidgets.QMessageBox.Save:
            self._save_project()
            return not self._has_unsaved_changes()
        return answer == QtWidgets.QMessageBox.Discard

    def closeEvent(self, event) -> None:
        """Offer to save unsaved changes before the window closes (GitHub #44)."""
        if self._confirm_discard("closing"):
            self._dirty_timer.stop()
            event.accept()
        else:
            event.ignore()

    def _new_project(self) -> None:
        """Discard the current project and start an empty one."""
        if not self._confirm_discard("starting a new project"):
            return
        self.adjust_box.setParent(None)
        self.tabs.clear()
        self._tabs = []
        self._tab_sig = None
        self.project = Project()
        self._project_path = None
        self.adjust_box.set_enabled(False)
        self.info.setText("No data loaded. Use 'Add file…' to begin.")
        self._refresh_sidebar()
        self._mark_saved()

    def _open_project(self) -> None:
        """Prompt for a saved project folder and load it."""
        if not self._confirm_discard("opening another project"):
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Open project folder")
        if not folder:
            return
        try:
            project, mode = load_project(folder)
        except Exception:
            QtWidgets.QMessageBox.critical(
                self, "Could not open project", traceback.format_exc(limit=2)
            )
            return
        self.project = project
        self._project_path = folder
        if mode in ("dark", "light") and mode != self._theme:
            self.set_theme(mode)
        self._apply_loaded_project()
        self._mark_saved()

    def _apply_loaded_project(self) -> None:
        """Rebuild the UI to reflect ``self.project`` (after open/load)."""
        has = self.project.active is not None
        self.adjust_box.set_enabled(has)
        if has:
            self.adjust_box.sync_crop_fields()
            self._build_tabs()
            self.refresh_all(reset_view=True)
        else:
            self.adjust_box.setParent(None)
            self.tabs.clear()
            self._tabs = []
            self._tab_sig = None
            self.info.setText("No data loaded. Use 'Add file…' to begin.")
        self._refresh_sidebar()
        self._update_title()

    def _save_project(self) -> None:
        """Save to the project's folder, or prompt for one if it was never saved."""
        if not self.project.datasets:
            QtWidgets.QMessageBox.information(
                self, "Nothing to save", "Load at least one dataset first."
            )
            return
        if self._project_path:
            self._write_project(self._project_path)
        else:
            self._save_project_as()

    def _save_project_as(self) -> None:
        """Prompt for a parent folder + name and save the project there."""
        if not self.project.datasets:
            QtWidgets.QMessageBox.information(
                self, "Nothing to save", "Load at least one dataset first."
            )
            return
        # Step 1: choose the location (parent folder).
        location = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose where to create the project folder"
        )
        if not location:
            return
        # Step 2: specify the project name -> a new sub-folder is created.
        default = self.project.name if self.project.name != "Untitled project" else ""
        name, ok = QtWidgets.QInputDialog.getText(
            self, "Project name", "Project folder name:", text=default
        )
        if not ok or not name.strip():
            return
        safe = "".join(c for c in name.strip() if c not in '\\/:*?"<>|').strip()
        if not safe:
            QtWidgets.QMessageBox.warning(
                self, "Invalid name", "Please enter a valid folder name."
            )
            return
        target = os.path.join(location, safe)
        if os.path.isdir(target) and os.listdir(target):
            ans = QtWidgets.QMessageBox.question(
                self,
                "Folder exists",
                f"'{safe}' already exists and is not empty.\nOverwrite its "
                "project contents?",
            )
            if ans != QtWidgets.QMessageBox.Yes:
                return
        self.project.name = safe
        self._write_project(target)

    def _write_project(self, folder: str) -> None:
        """Write the project to ``folder`` and update the title and status bar."""
        try:
            save_project(self.project, folder, theme=self._theme)
        except Exception:
            QtWidgets.QMessageBox.critical(
                self, "Save failed", traceback.format_exc(limit=2)
            )
            return
        self._project_path = folder
        self.project.name = (
            os.path.basename(os.path.normpath(folder)) or self.project.name
        )
        self._mark_saved()
        self.statusBar().showMessage(f"Project saved to: {folder}", 5000)

    def _update_title(self) -> None:
        """Set the window title: the saved-project path, and "*" while unsaved."""
        suffix = f" — {self._project_path}" if self._project_path else ""
        self.setWindowTitle(f"aerosoltools viewer[*]{suffix}")
        self.setWindowModified(self._has_unsaved_changes())

    # -- theme -------------------------------------------------------------
    def set_theme(self, mode: str) -> None:
        """Switch between the 'dark' and 'light' themes at runtime."""
        if mode not in ("dark", "light"):
            return
        self._theme = mode
        app = QtWidgets.QApplication.instance()
        if app is not None:
            theme.apply_qt_theme(app, mode)
        theme.apply_mpl_theme(mode)
        # Update existing figures' face colours, then redraw their contents so
        # the line colours pick up the new prop_cycle.
        for tab in self._tabs:
            fig = getattr(tab, "figure", None)
            if fig is None:
                continue
            fig.set_facecolor(theme.fig_facecolor())
            for ax in fig.axes:
                ax.set_facecolor(theme.axes_facecolor())
        self.refresh_all(reset_view=False)
        if hasattr(self, "_theme_group"):  # keep the View-menu radio in sync
            for act in self._theme_group.actions():
                act.setChecked(act.text().lower() == mode)

    # -- tab management ----------------------------------------------------
    def _build_tabs(self) -> None:
        """(Re)create the tab set appropriate to the active dataset's shape.

        Top row = panes tied to the single active dataset (including the single
        PSD pane with lognormal fitting, shown for size-resolved data). Bottom
        row = panes that summarise or compare several datasets (including the PSD
        comparison pane). The 2D heatmap, PM-bands and single PSD panes are only
        built for a size-resolved active dataset.
        """
        # Remember the open tab so a dataset switch that rebuilds the tab set
        # (e.g. moving between a 1D and a 2D dataset) stays on the same pane when
        # it still exists, instead of snapping back to "Raw data".
        prev_tab = self.tabs.current_text() if self._tabs else None

        # Detach the shared adjustments box before clearing the tabs, so
        # deleting the old Time series tab does not destroy it.
        self.adjust_box.setParent(None)

        self.tabs.clear()
        self._tabs = []

        # Top row: panes tied to the single active dataset.
        raw = RawDataTab(self)
        meta = MetadataTab(self)
        ts = TimeSeriesTab(self)
        ts.attach_adjust_controls(self.adjust_box)
        self.tabs.add_tab(raw, "Raw data", 0)
        self.tabs.add_tab(meta, "Metadata", 0)
        self.tabs.add_tab(ts, "Time series", 0)
        self._tabs += [raw, meta, ts]
        # Decay / source fitting is for particle concentrations, not weather.
        if not isinstance(self.obj, Environmental1D):
            decay = DecayTab(self)
            self.tabs.add_tab(decay, "Decay / Source", 0)
            self._tabs.append(decay)

        # Single-view 2D plots that follow the active dataset (top row): the
        # heatmap, PM bands, and the single-dataset PSD pane (which fits).
        if helpers.is_2d(self.obj):
            heat = HeatmapTab(self)
            pm = PMBandsTab(self)
            dep = DepositionTab(self)
            single_psd = SinglePSDTab(self)
            self.tabs.add_tab(heat, "2D heatmap", 0)
            self.tabs.add_tab(pm, "PM bands", 0)
            self.tabs.add_tab(dep, "Deposition", 0)
            self.tabs.add_tab(single_psd, "PSD", 0)
            self._tabs += [heat, pm, dep, single_psd]

        # Correlated APS (Aerosol3d): the aerodynamic↔optical comparison pane.
        if isinstance(self.active_obj, Aerosol3d) and self.active_obj.is_correlated:
            aero_opt = AeroOpticalTab(self)
            self.tabs.add_tab(aero_opt, "Aero ↔ Optical", 0)
            self._tabs.append(aero_opt)

        # Bottom row: panes that summarise or compare several datasets, including
        # the multi-dataset PSD comparison pane (display only, no fitting).
        summ = SummaryTab(self)
        overlay = OverlayTab(self)
        correlation = CorrelationTab(self)
        psd_cmp = ComparisonPSDTab(self)
        self.tabs.add_tab(summ, "Summary", 1)
        self.tabs.add_tab(overlay, "Overlay", 1)
        self.tabs.add_tab(correlation, "Correlation", 1)
        self.tabs.add_tab(psd_cmp, "PSD comparison", 1)
        self._tabs += [summ, overlay, correlation, psd_cmp]
        # Wind rose: once any dataset brings wind (a weather station).
        if any(has_wind(ds.obj) for ds in self.project.datasets):
            rose = WindRoseTab(self)
            self.tabs.add_tab(rose, "Wind rose", 1)
            self._tabs.append(rose)

        self.tabs.finalize()
        # Restore the previously open pane when it survived the rebuild.
        if prev_tab:
            self.tabs.select_text(prev_tab)
        self._tab_sig = self._shape_sig()

    def refresh_all(self, reset_view: bool = False) -> None:
        """Update the info bar, dtype/density controls, and every tab.

        Args:
            reset_view: When True, plot tabs autoscale to the (possibly new)
                data range. When False, they preserve the current zoom/pan so
                that incremental actions (e.g. marking a task) don't snap the
                view back to the full range.
        """
        self._reset_view = reset_view
        self._sync_header()
        for tab in self._tabs:
            try:
                tab.refresh()
            except Exception:
                traceback.print_exc()
        # A refresh follows most data changes (a correction applied, a shift,
        # a density): bring the attention markers up to date with them.
        self._refresh_sidebar()

    def _sync_header(self) -> None:
        """Refresh the bottom status line for the active dataset."""
        if self.obj is None:
            return
        dtype, unit = helpers.describe(self.obj)
        rows = self.obj.data.shape[0]
        ds = self.project.active
        n = len(self.project.datasets)
        pos = self.project.index_of(ds.id) + 1 if ds is not None else 0
        label = ds.label if ds is not None else ""
        self.info.setText(
            f"[{pos}/{n}] {label}  |  {self.source_instrument}  |  "
            f"{type(self.obj).__name__}  |  dtype = {dtype}  |  unit = {unit}  |  "
            f"{rows} time steps  |  file: {os.path.basename(self.source_path or '')}"
        )

    def set_active_axis(self, axis: str) -> None:
        """Set which APS size axis (aerodynamic/optical) the tabs show, and refresh."""
        self._active_axis = (
            axis if axis in ("aerodynamic", "optical") else "aerodynamic"
        )
        self.refresh_all(reset_view=True)

    @staticmethod
    def _is_elpi(obj) -> bool:
        """True if ``obj`` is an ELPI dataset (whose sizes are density-dependent)."""
        return helpers.is_elpi(obj)

    def apply_density(self, value: float, all_datasets: bool = False) -> None:
        """Set the particle density on the active (or all) dataset(s) and refresh.

        Other 2D datasets take the new density for mass-based conversions only.
        An ELPI dataset's sizes and numbers depend on its density, so it changes
        only as the active dataset, and only when it came from a raw file: an
        export keeps the density the Dekati software calculated it at, and "all
        datasets" never reaches an ELPI (GitHub #43). It used to recalculate
        every ELPI in the project, whether asked to or not. Used by the Metadata
        tab's density control, which asks before changing a raw ELPI.
        """
        active = self.project.active
        if active is None:
            return
        targets = [
            ds
            for ds in (list(self.project.datasets) if all_datasets else [active])
            if not helpers.is_elpi(ds.obj)
            or (ds is active and helpers.elpi_from_raw(ds.obj))
        ]
        try:
            for ds in targets:
                if helpers.is_2d(ds.obj):
                    ds.obj.set_density(value)
                    ds.touch()  # diameters changed → invalidate derived-copy cache
        except Exception:
            QtWidgets.QMessageBox.warning(
                self, "set_density failed", traceback.format_exc(limit=1)
            )
            return
        self.refresh_all(reset_view=True)
