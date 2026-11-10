"""Project / dataset container for the multi-dataset GUI.

A :class:`Project` holds an ordered collection of :class:`Dataset` objects (the
files the user has loaded) plus a single *active* dataset that the single-view
tabs follow. User-defined activities/tasks live on the **project** (not on any
one dataset): they are stored once here and projected onto their in-scope
datasets' time axes. Each activity has a *scope* — a set of dataset ids, or
None for "all datasets" — so a task can apply to one instrument, a chosen few,
or every dataset, rather than always being forced onto all of them.

This module is intentionally Qt-free so the data model can be reasoned about and
tested independently of the widgets.
"""

from __future__ import annotations

import itertools
import os
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from ..._core.activities import _merge_periods
from ..logic import helpers
from .derived_cache import DerivedCache
from .fit_specs import PsdFitSpec

# Process-wide counter giving every dataset a stable, unique id.
_ID = itertools.count(1)

Period = Tuple[pd.Timestamp, pd.Timestamp]

# Fixed, theme-independent palette (Matplotlib "tab10") used to give every
# dataset a stable colour that follows it across every plot (Overlay, PSD, …),
# so the same dataset is always the same colour regardless of how many are
# shown or in what order. Users can override a dataset's colour (see the
# sidebar); the assignment here just picks a sensible, distinct default.
DEFAULT_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def _intersect_periods(groups: List[List[Period]]) -> List[Period]:
    """Periods covered by *every* group (each group merged first)."""
    current = _merge_periods(groups[0])
    for group in groups[1:]:
        other = _merge_periods(group)
        overlaps: List[Period] = []
        for a_start, a_end in current:
            for b_start, b_end in other:
                start, end = max(a_start, b_start), min(a_end, b_end)
                if start < end:
                    overlaps.append((start, end))
        current = overlaps
        if not current:
            break
    return current


def shade_of(base: Optional[str], k: int, n: int) -> str:
    """Return the ``k``-th of ``n`` distinct lightness shades of ``base``.

    Used to colour several activities of one dataset: they read as clearly
    related to the dataset's base colour (e.g. shades of green) while staying
    distinguishable. ``k=0..n-1`` maps to a darker→lighter spread around the base
    lightness; a single shade (``n<=1``) returns the base unchanged. Falls back
    to a mid grey when ``base`` is unset/invalid.
    """
    import colorsys

    from matplotlib.colors import to_hex, to_rgb

    if not base:
        base = "#7f7f7f"
    try:
        r, g, b = to_rgb(base)
    except (ValueError, TypeError):
        r, g, b = to_rgb("#7f7f7f")
    if n <= 1:
        return to_hex((r, g, b))
    h, lightness, s = colorsys.rgb_to_hls(r, g, b)
    # Spread the lightness multiplicatively from ~0.7·L (dark) to ~1.3·L (light).
    t = k / (n - 1)
    factor = 0.7 + 0.6 * t
    new_l = min(0.92, max(0.12, lightness * factor))
    nr, ng, nb = colorsys.hls_to_rgb(h, new_l, s)
    return to_hex((nr, ng, nb))


class Dataset:
    """One loaded file (or a derived/combined result) inside a project."""

    def __init__(
        self,
        obj,
        source_path: Optional[str],
        instrument_key: str,
        label: Optional[str] = None,
    ):
        """Create a dataset wrapper.

        Args:
            obj: The loaded aerosol object.
            source_path: Original file path, or None for a derived dataset.
            instrument_key: Loader / instrument name.
            label: Display name; defaults to the file stem or ``Dataset <id>``.
        """
        self.id: int = next(_ID)
        self.obj = obj
        # Bumped by :meth:`touch` on every data-changing mutation of ``obj``
        # (crop/rebin/smooth/shift, calibration apply/reset, set_density). The
        # derived-copy cache keys on it, so a stale converted view can never be
        # handed out. See gui/state/derived_cache.py.
        self.generation: int = 0
        self.source_path = source_path
        self.instrument_key = instrument_key
        if label:
            self.label = label
        elif source_path:
            self.label = os.path.splitext(os.path.basename(source_path))[0]
        else:
            self.label = f"Dataset {self.id}"
        # Raw files behind this dataset, used so 'Save project' archives every
        # source involved in the analysis. A plain loaded dataset is backed by
        # its own file; a derived/combined dataset is backed by the union of its
        # constituents' raw files (set via _add_derived_dataset).
        self.contributing_files: List[str] = [source_path] if source_path else []
        # Comparison-tab state (kept on the dataset so it survives tab
        # rebuilds): a *view-only* time shift for manual peak alignment in the
        # Overlay tab, and whether the dataset is included in the Overlay /
        # Combined PSD comparisons.
        self.view_shift: pd.Timedelta = pd.Timedelta(0)
        self.overlay_on: bool = True
        self.psd_on: bool = True
        self.summary_on: bool = True
        # Stable plot colour for this dataset, followed across every plot. None
        # until assigned by the owning Project (or the user); see DEFAULT_PALETTE.
        self.color: Optional[str] = None
        # Reversible calibration state (see gui/calibration.py). ``calibration``
        # is a CalibrationModel.to_dict() (JSON-safe) or None; ``_cal_baseline``
        # is a snapshot of the uncalibrated object taken when calibration was first
        # applied, so the correction can be toggled on/off or reset from any pane.
        self.calibration: Optional[dict] = None
        self.calibration_enabled: bool = False
        self._cal_baseline = None
        # Lognormal PSD fits, keyed by activity name (e.g. "All data", "Task 1").
        # Each value is a typed ``PsdFitSpec`` (gui/fit_specs.py) holding the
        # lognormal modes + whether they were optimized. Stored per dataset
        # because a fit describes that instrument's PSD for one activity;
        # persisted in the project file and dropped when the activity is edited
        # or removed (see Project).
        self.psd_fits: Dict[str, PsdFitSpec] = {}
        # Decay / source fits for the Decay pane. Each entry is a live spec dict
        # ``{"window": (start, end), "metric": str, "model": str,
        # "optimized": bool, "overrides": {...}, "per_bin": bool}`` describing one
        # marked region (the tab mutates it in place and hangs a transient
        # ``_result`` on it); the fit results themselves are recomputed on load so
        # they track density/calibration changes. Persisted via the typed
        # ``DecayFitSpec`` (gui/fit_specs.py); stored per dataset and saved with
        # the project.
        self.decay_fits: List[dict] = []
        # Per-activity plot colours for the PSD-comparison pane, keyed by
        # activity name. Empty by default: each activity then auto-shades the
        # dataset's base colour; a user override is stored here and persisted.
        self.activity_colors: Dict[str, str] = {}
        # Attention marker (GitHub #45; see gui/logic/attention.py): warnings
        # the loader raised, notes from building this dataset (e.g. a join of
        # recordings with different settings), and the keys of the items the
        # user dismissed. All persisted with the project.
        self.load_warnings: List[str] = []
        self.notes: List[str] = []
        self.dismissed: Set[str] = set()

    def touch(self) -> None:
        """Mark ``obj``'s data as changed, invalidating this dataset's cache.

        Called at every mutation site (crop/rebin/smooth/shift, calibration
        apply/reset, ``set_density``). Bumping the generation is the *only* way
        data-change is signalled to the derived-copy cache — no layer sets
        ``generation`` directly.
        """
        self.generation += 1

    @property
    def instrument(self) -> str:
        """Instrument name (the loader key, falling back to the object's own)."""
        return self.instrument_key or getattr(self.obj, "instrument", "Unknown")

    @property
    def serial_number(self) -> str:
        """Instrument serial number, or a placeholder when unavailable."""
        return getattr(self.obj, "serial_number", "Unknown serial number")

    def time_span(self) -> Optional[Period]:
        """Return ``(start, end)`` timestamps, or ``None`` for empty data."""
        t = getattr(self.obj, "time", None)
        if t is None or len(t) == 0:
            return None
        return pd.Timestamp(t.min()), pd.Timestamp(t.max())

    def n_points(self) -> int:
        """Number of time steps in the dataset (0 if empty)."""
        return int(self.obj.data.shape[0]) if self.obj is not None else 0


class Project:
    """An ordered set of datasets with a shared, project-level task registry."""

    def __init__(self, name: str = "Untitled project"):
        """Create an empty project with the given name."""
        self.name = name
        self.datasets: List[Dataset] = []
        self.active_id: Optional[int] = None
        # Memoised basis conversions for the display tabs, keyed by dataset
        # generation (see gui/state/derived_cache.py). The single façade the view
        # layer uses to obtain a converted view; invalidated by Dataset.touch().
        self.derived = DerivedCache()
        # name -> list of (start, end). "All data" is intentionally NOT stored
        # here; each dataset manages its own "All data" span over its own range.
        self.activities: Dict[str, List[Period]] = {}
        # name -> the set of dataset ids the activity applies to, or None meaning
        # "all datasets" (the shared default and the back-compat state for
        # projects saved before scoping existed). A scoped activity is only
        # projected onto its listed datasets, so marking a task on one instrument
        # need not force it onto instruments that have no data in that span.
        self.activity_scopes: Dict[str, Optional[Set[int]]] = {}
        # name -> an explicit colour the user picked for that task, as "#rrggbb".
        # Only the tasks the user actually chose a colour for appear here; the
        # rest take the next free colour from the shared palette (see
        # aerosoltools._core._shading.activity_colors). Passed to every plot as
        # the ``activity_colors`` override, so a task looks the same everywhere.
        # (Dataset.activity_colors is a different thing: a per-*dataset* curve
        # colour used only by the PSD-comparison pane.)
        self.activity_colors: Dict[str, str] = {}
        # Cached Summary-tab results so reopening a project shows the computed
        # values (and the STEL/OEL/window inputs) directly, without recomputing.
        # ``cache`` is keyed by summary kind; each value is a typed
        # ``SummaryCacheEntry`` (gui/summary_cache.py) holding the table plus an
        # input signature used to flag the values stale when tasks/data/settings
        # change. Serialized by projectio.py. ``active_kind`` is the shown kind.
        self.summary_state: Dict = {"active_kind": None, "cache": {}}
        # Concentration-threshold (e.g. OEL) overlays, keyed by a plot tab's
        # ``export_tag`` ("timeseries"/"overlay"/"heatmap"). Each value is a
        # ``{"on": bool, "value": str, "label": str}`` state. Held on the project
        # (not the tab) so the line survives tab rebuilds and is saved with the
        # project. See gui/widgets.ThresholdControls and projectio.py.
        self.plot_thresholds: Dict[str, dict] = {}
        # The Overlay tab's plotted variables, one dict per series:
        # ``{"ds_id", "metric", "axis", "on"}``. Held on the project (not the
        # tab) so the plot survives a tab rebuild and is saved with the project
        # — the tab starts empty and is built up by hand (GitHub #39).
        self.overlay_series: List[dict] = []

    # -- dataset access ----------------------------------------------------
    @property
    def active(self) -> Optional[Dataset]:
        """The active :class:`Dataset`, or None."""
        return self.get(self.active_id)

    def get(self, ds_id: Optional[int]) -> Optional[Dataset]:
        """Return the dataset with id ``ds_id``, or None."""
        if ds_id is None:
            return None
        return next((d for d in self.datasets if d.id == ds_id), None)

    def index_of(self, ds_id: int) -> int:
        """Return the position of ``ds_id`` in the dataset list, or -1."""
        for i, d in enumerate(self.datasets):
            if d.id == ds_id:
                return i
        return -1

    def reorder(self, ids) -> None:
        """Put the datasets in the order of ``ids`` (GitHub #44).

        The project's order is the one every tab, legend and the saved project
        use. Unknown ids are ignored and any dataset missing from ``ids`` keeps
        its place at the end, so a partial list can never drop a dataset.
        """
        by_id = {d.id: d for d in self.datasets}
        ordered = [by_id.pop(i) for i in ids if i in by_id]
        self.datasets = ordered + [d for d in self.datasets if d.id in by_id]

    def add_dataset(self, ds: Dataset) -> Dataset:
        """Append a dataset, projecting the shared activities onto it."""
        self.datasets.append(ds)
        self._apply_activities(ds)
        self.assign_color(ds)
        if self.active_id is None:
            self.active_id = ds.id
        return ds

    def assign_color(self, ds: Dataset) -> None:
        """Give ``ds`` a stable default colour if it has none.

        Picks the first palette colour not already used by another dataset, so
        every dataset starts out visually distinct; falls back to cycling the
        palette once every colour is in use. A colour the user set is kept.
        """
        if ds.color:
            return
        used = {d.color for d in self.datasets if d is not ds and d.color}
        for c in DEFAULT_PALETTE:
            if c not in used:
                ds.color = c
                return
        ds.color = DEFAULT_PALETTE[(len(self.datasets) - 1) % len(DEFAULT_PALETTE)]

    def remove_dataset(self, ds_id: int) -> None:
        """Remove a dataset, dropping it from any activity scopes and reactivating."""
        ds = self.get(ds_id)
        if ds is None:
            return
        self.datasets.remove(ds)
        # ... and from the Overlay plot, whose series name datasets by id.
        self.overlay_series = [
            sp for sp in self.overlay_series if sp.get("ds_id") != ds_id
        ]
        # Drop the removed dataset from every explicit activity scope so a stale
        # id can never keep an activity "assigned" to a dataset that is gone.
        for ids in self.activity_scopes.values():
            if ids is not None:
                ids.discard(ds_id)
        if self.active_id == ds_id:
            self.active_id = self.datasets[0].id if self.datasets else None

    def set_active(self, ds_id: int) -> None:
        """Make ``ds_id`` the active dataset if it exists."""
        if self.get(ds_id) is not None:
            self.active_id = ds_id

    # -- project-level activities (optionally scoped to some datasets) ------
    def user_activities(self) -> List[str]:
        """Names of the user tasks (excludes per-dataset 'All data')."""
        return list(self.activities.keys())

    def activity_scope(self, name: str) -> Optional[Set[int]]:
        """The dataset ids a task applies to, or None for 'all datasets'."""
        return self.activity_scopes.get(name)

    def applies_to(self, name: str, ds_id: int) -> bool:
        """Whether task ``name`` applies to dataset ``ds_id`` (None scope = all)."""
        ids = self.activity_scopes.get(name)
        return ids is None or ds_id in ids

    def _project_activity(self, ds: Dataset, name: str, periods) -> None:
        """Apply (in scope) or remove (out of scope) one task on one dataset."""
        if self.applies_to(name, ds.id):
            helpers.set_activity_periods(ds.obj, name, periods)
        else:
            helpers.delete_activity(ds.obj, name)

    def _apply_activities(self, ds: Dataset) -> None:
        """(Re)apply every in-scope activity onto a single dataset's time axis."""
        for name, periods in self.activities.items():
            self._project_activity(ds, name, periods)

    def reapply_all(self) -> None:
        """Re-project the whole registry onto every dataset (honouring scope)."""
        for ds in self.datasets:
            self._apply_activities(ds)

    def add_activity(
        self, name: str, start, end, scope: Optional[Set[int]] = None
    ) -> None:
        """Append one occurrence to a task and sync it onto its datasets.

        ``scope`` sets the datasets a *new* task applies to (a set of dataset
        ids, or None for all datasets); it is ignored for a task that already
        exists (its current scope is kept, the occurrence is just added).
        """
        if name not in self.activities:
            self.activity_scopes[name] = None if scope is None else set(scope)
        periods = list(self.activities.get(name, []))
        periods.append((pd.Timestamp(start), pd.Timestamp(end)))
        self.set_activity_periods(name, periods)

    def add_activity_periods(
        self, name: str, periods, scope: Optional[Set[int]] = None
    ) -> None:
        """Add several occurrences to a task at once (GitHub #44).

        Periods that overlap or touch -- among the new ones or with the task's
        existing ones -- are merged into one, as marking a task twice adds to
        it. ``scope`` is as for :meth:`add_activity`.
        """
        if name not in self.activities:
            self.activity_scopes[name] = None if scope is None else set(scope)
        merged = _merge_periods(
            list(self.activities.get(name, []))
            + [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in periods]
        )
        self.set_activity_periods(name, merged)

    def set_activity_periods(
        self, name: str, periods, scope: Optional[Set[int]] = None
    ) -> None:
        """Replace a task's full period list and sync it onto its datasets.

        Editing a task changes which samples it covers, so any stored PSD fit
        for it is now stale and is dropped (the user re-fits the new data).
        ``scope`` sets the datasets a *new* task applies to (None = all); an
        existing task keeps its scope, as in :meth:`add_activity`.
        """
        norm: List[Period] = [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in periods]
        if name not in self.activity_scopes:
            # A new task takes ``scope``; an existing task without a recorded
            # scope (projects saved before scoping existed) applies to all.
            new = name not in self.activities
            self.activity_scopes[name] = (
                set(scope) if new and scope is not None else None
            )
        self.activities[name] = norm
        for ds in self.datasets:
            self._project_activity(ds, name, norm)
            ds.psd_fits.pop(name, None)

    def set_activity_scope(self, name: str, scope: Optional[Set[int]]) -> None:
        """Set which datasets a task applies to and re-project it accordingly.

        Args:
            name: Task to rescope.
            scope: Set of dataset ids the task applies to, or None for all
                datasets. Datasets dropped from the scope lose the task's mask;
                datasets added to it gain it. A rescoped dataset's stale PSD fit
                for the task is dropped.
        """
        if name not in self.activities:
            return
        self.activity_scopes[name] = None if scope is None else set(scope)
        periods = self.activities[name]
        for ds in self.datasets:
            self._project_activity(ds, name, periods)
            ds.psd_fits.pop(name, None)

    def set_activity_color(self, name: str, color: Optional[str]) -> None:
        """Pin a task's plot colour, or clear it back to the palette."""
        if color:
            self.activity_colors[name] = str(color)
        else:
            self.activity_colors.pop(name, None)

    def combine_activities(
        self, names: Sequence[str], new_name: str, mode: str = "union"
    ) -> List[Period]:
        """Create a task from the periods of two or more existing ones.

        The originals are kept — they are the user's to delete afterwards.

        Args:
            names: Tasks to combine (at least two).
            new_name: Name of the task to create; must be free.
            mode: ``"union"`` — every moment covered by *any* of them, with
                touching or overlapping periods merged; ``"intersection"`` —
                only the moments covered by *all* of them.

        Returns:
            The combined period list (empty for an intersection that never
            overlaps — the task is still created, so it is visible and can be
            deleted).

        Raises:
            ValueError: If fewer than two known tasks are named, ``new_name`` is
                already in use, or ``mode`` is not one of the two.
        """
        if mode not in ("union", "intersection"):
            raise ValueError(f"Unknown combine mode {mode!r}.")
        known = [n for n in names if n in self.activities]
        if len(known) < 2:
            raise ValueError("Pick at least two existing activities to combine.")
        if new_name in self.activities:
            raise ValueError(f"A task named {new_name!r} already exists.")

        spans = [self.activities[n] for n in known]
        combined = _merge_periods(
            [p for group in spans for p in group]
            if mode == "union"
            else _intersect_periods(spans)
        )
        # The combined task covers whatever its sources covered, so it applies
        # wherever any of them did; a source scoped to "all datasets" wins.
        scopes = [self.activity_scopes.get(n) for n in known]
        scope: Optional[Set[int]] = None
        if all(sc is not None for sc in scopes):
            scope = set().union(*scopes)
        self.set_activity_periods(new_name, combined, scope=scope)
        return combined

    def delete_activity(self, name: str) -> None:
        """Remove a task from the registry, every dataset, and its PSD fits."""
        self.activities.pop(name, None)
        self.activity_scopes.pop(name, None)
        self.activity_colors.pop(name, None)
        for ds in self.datasets:
            helpers.delete_activity(ds.obj, name)
            ds.psd_fits.pop(name, None)
            for spec in ds.decay_fits:  # a P₀ locked to it is released
                if spec.get("bg_activity") == name:
                    spec["bg_activity"] = None

    def rename_activity(self, old_name: str, new_name: str) -> None:
        """Rename a shared task across the registry, every dataset, and PSD fits.

        Args:
            old_name: Current task name.
            new_name: New task name; must not already be in use.

        Raises:
            ValueError: If ``old_name`` is unknown or ``new_name`` collides
                with an existing task.
        """
        if old_name == new_name:
            return
        if old_name not in self.activities:
            raise ValueError(f"No task named {old_name!r} to rename.")
        if new_name in self.activities:
            raise ValueError(f"A task named {new_name!r} already exists.")
        self.activities[new_name] = self.activities.pop(old_name)
        if old_name in self.activity_scopes:
            self.activity_scopes[new_name] = self.activity_scopes.pop(old_name)
        if old_name in self.activity_colors:
            self.activity_colors[new_name] = self.activity_colors.pop(old_name)
        for ds in self.datasets:
            helpers.rename_activity(ds.obj, old_name, new_name)
            if old_name in ds.psd_fits:
                ds.psd_fits[new_name] = ds.psd_fits.pop(old_name)
            for spec in ds.decay_fits:  # a P₀ locked to it follows the rename
                if spec.get("bg_activity") == old_name:
                    spec["bg_activity"] = new_name
