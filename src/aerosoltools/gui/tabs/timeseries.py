"""Time series tab with interactive activity marking."""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import pandas as pd
from matplotlib.widgets import SpanSelector

from ..._core import _shading
from ..logic import exposure_limits, helpers
from ..logic import periods as period_text
from ..qt import QtCore, QtGui, QtWidgets
from ..view.numbers import parse_number
from ..view.widgets import ThresholdControls
from ._base import _PlotTab


class ActivityEditorDialog(QtWidgets.QDialog):
    """Add, remove, or adjust the time periods of a single activity.

    Lets the user fine-tune a task's occurrences (each a start/end pair)
    without deleting and re-marking the whole activity. Periods can also be
    pasted from the clipboard — two columns, start and end, e.g. copied from
    Excel — and copied back out the same way.
    """

    def __init__(self, parent, name, periods, default_start, default_end):
        """Build the period table and add/remove/paste/copy controls.

        Args:
            parent: Parent widget.
            name: Activity being edited.
            periods: Existing ``(start, end)`` pairs.
            default_start: Default start for newly added rows (the start of the
                data, which also dates pasted clock times such as ``10:30``).
            default_end: Default end for newly added rows.
        """
        super().__init__(parent)
        self.setWindowTitle(f"Edit periods — {name}")
        self.resize(520, 340)
        self._default = (default_start, default_end)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(
            QtWidgets.QLabel(
                f"Periods for '{name}'. Adjust the start/end times, add/remove "
                "rows, or paste a list of periods."
            )
        )

        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Start", "End"])
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Stretch
        )
        layout.addWidget(self.table, stretch=1)

        for start, end in periods:
            self._add_row(start, end)
        # An activity without periods gets one editable placeholder row, which a
        # paste replaces rather than keeps.
        self._placeholder = not periods
        if not periods:
            self._add_row()

        row = QtWidgets.QHBoxLayout()
        add_btn = QtWidgets.QPushButton("Add period")
        add_btn.clicked.connect(lambda: self._add_row())
        rem_btn = QtWidgets.QPushButton("Remove selected")
        rem_btn.clicked.connect(self._remove_row)
        paste_btn = QtWidgets.QPushButton("Paste periods")
        paste_btn.setToolTip(
            "Add periods from the clipboard: two columns, start and end — e.g. "
            "copied from Excel. Extra columns (a name, a row number) and a header "
            "row are ignored. Times without a date are placed on the first day of "
            "the data; dd-mm-yyyy vs mm-dd-yyyy is decided by which fits the data."
        )
        paste_btn.clicked.connect(self._paste)
        copy_btn = QtWidgets.QPushButton("Copy periods")
        copy_btn.setToolTip(
            "Copy these periods to the clipboard as two tab-separated columns — "
            "they paste into Excel as Start/End columns, or into another activity."
        )
        copy_btn.clicked.connect(self._copy)
        row.addWidget(add_btn)
        row.addWidget(rem_btn)
        row.addStretch(1)
        row.addWidget(paste_btn)
        row.addWidget(copy_btn)
        layout.addLayout(row)

        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _make_editor(self, value) -> QtWidgets.QDateTimeEdit:
        """Return a datetime editor initialised to ``value``."""
        editor = QtWidgets.QDateTimeEdit()
        editor.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        editor.setCalendarPopup(True)
        editor.setDateTime(QtCore.QDateTime(pd.Timestamp(value).to_pydatetime()))
        return editor

    def _add_row(self, start=None, end=None) -> None:
        """Append a start/end editor row (defaulting where unset)."""
        start = self._default[0] if start is None else start
        end = self._default[1] if end is None else end
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setCellWidget(r, 0, self._make_editor(start))
        self.table.setCellWidget(r, 1, self._make_editor(end))

    def _remove_row(self) -> None:
        """Remove the currently selected period row."""
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def _row_values(self, r: int) -> tuple[pd.Timestamp, pd.Timestamp]:
        """The start and end shown in row ``r``."""
        start = pd.Timestamp(self.table.cellWidget(r, 0).dateTime().toPyDateTime())
        end = pd.Timestamp(self.table.cellWidget(r, 1).dateTime().toPyDateTime())
        return start, end

    def _only_placeholder(self) -> bool:
        """True while the table holds just the untouched placeholder row."""
        if not self._placeholder or self.table.rowCount() != 1:
            return False
        shown = tuple(t.floor("s") for t in self._row_values(0))
        default = tuple(pd.Timestamp(t).floor("s") for t in self._default)
        return shown == default

    def _paste(self) -> None:
        """Add the periods on the clipboard."""
        self.paste_text(QtWidgets.QApplication.clipboard().text())

    def paste_text(self, text: str) -> None:
        """Add the periods found in ``text`` and say what was read.

        Args:
            text: Rows of start/end pairs, as
                :func:`~aerosoltools.gui.logic.periods.parse_periods` reads them
                (tab-, semicolon- or comma-separated, …).
        """
        parsed = period_text.parse_periods(text, *self._default)
        if not parsed.periods:
            self.status.setText(
                "No start/end pairs found on the clipboard. Copy two columns — "
                "start and end times — and paste again."
            )
            return
        if self._only_placeholder():
            self.table.setRowCount(0)
        self._placeholder = False
        for start, end in parsed.periods:
            self._add_row(start, end)
        msg = f"Pasted {len(parsed.periods)} period(s)."
        if parsed.dayfirst is not None:
            order = "day-month-year" if parsed.dayfirst else "month-day-year"
            msg += f" Dates were read as {order}."
        if parsed.skipped:
            msg += (
                f" {parsed.skipped} row(s) had no valid start and end (or an end "
                "not after the start) and were skipped."
            )
        self.status.setText(msg)

    def _copy(self) -> None:
        """Put the periods on the clipboard as Start/End columns."""
        periods = self.periods()
        QtWidgets.QApplication.clipboard().setText(period_text.format_periods(periods))
        self.status.setText(f"Copied {len(periods)} period(s) to the clipboard.")

    def periods(self) -> list:
        """Return the edited list of ``(start, end)`` pairs (end > start only)."""
        out = []
        for r in range(self.table.rowCount()):
            start, end = self._row_values(r)
            if end > start:
                out.append((start, end))
        return out


def _color_icon(hex_color: str, size: int = 12) -> "QtGui.QIcon":
    """A small filled square in ``hex_color``, for the activities list."""
    pix = QtGui.QPixmap(size, size)
    pix.fill(QtGui.QColor(hex_color))
    return QtGui.QIcon(pix)


class CombineActivitiesDialog(QtWidgets.QDialog):
    """Build one activity out of two or more existing ones.

    The originals are kept unless *Delete the combined activities afterwards*
    is ticked, which saves removing a long list of them one by one (GitHub #37).
    """

    def __init__(self, parent, names):
        """Build the activity checklist, the union/intersection choice and name.

        Args:
            parent: Parent widget.
            names: The project's user activity names.
        """
        super().__init__(parent)
        self.setWindowTitle("Combine activities")
        self.resize(380, 420)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel("Combine these activities:"))

        self.list = QtWidgets.QListWidget()
        for name in names:
            item = QtWidgets.QListWidgetItem(name)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Unchecked)
            self.list.addItem(item)
        self.list.itemChanged.connect(lambda _item: self._suggest_name())
        layout.addWidget(self.list, stretch=1)

        self.mode = QtWidgets.QComboBox()
        self.mode.addItem("Union — every period of any of them", "union")
        self.mode.addItem("Intersection — only where they overlap", "intersection")
        self.mode.setToolTip(
            "Union merges overlapping periods into one.\n"
            "Intersection keeps only the time all the chosen activities cover — "
            "'sanding *while* extraction was off' — and is empty if they never "
            "overlap."
        )
        layout.addWidget(self.mode)

        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("Name for the combined activity")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("New name:"))
        row.addWidget(self.name, stretch=1)
        layout.addLayout(row)

        self.delete_sources = QtWidgets.QCheckBox(
            "Delete the combined activities afterwards"
        )
        self.delete_sources.setToolTip(
            "Remove the activities you combined once the new one is made, "
            "rather than deleting them one by one. Off by default — the "
            "combined activity is created either way."
        )
        layout.addWidget(self.delete_sources)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _suggest_name(self) -> None:
        """Offer 'A + B' as the name until the user types one of their own."""
        if self.name.isModified():
            return
        chosen = self.selected()
        self.name.setText(" + ".join(chosen) if len(chosen) >= 2 else "")

    def selected(self) -> list:
        """Names of the ticked activities, in list order."""
        return [
            self.list.item(r).text()
            for r in range(self.list.count())
            if self.list.item(r).checkState() == QtCore.Qt.Checked
        ]


class ActivityScopeDialog(QtWidgets.QDialog):
    """Choose which datasets an activity applies to.

    An activity can be shared across every dataset ("All datasets") or scoped to
    a chosen subset, so a task marked on one instrument need not be forced onto
    instruments that have no data in that time span.
    """

    def __init__(self, parent, name, datasets, current_scope):
        """Build the 'all datasets' toggle and the per-dataset checklist.

        Args:
            parent: Parent widget.
            name: Activity being scoped.
            datasets: The project's datasets (each with ``id`` and ``label``).
            current_scope: Set of dataset ids the activity currently applies to,
                or ``None`` for all datasets.
        """
        super().__init__(parent)
        self.setWindowTitle(f"Applies to — {name}")
        self.resize(360, 380)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel(f"Which datasets does '{name}' apply to?"))

        self.all_chk = QtWidgets.QCheckBox("All datasets (shared)")
        self.all_chk.setChecked(current_scope is None)
        self.all_chk.toggled.connect(self._on_all_toggled)
        layout.addWidget(self.all_chk)

        self.list = QtWidgets.QListWidget()
        for ds in datasets:
            item = QtWidgets.QListWidgetItem(ds.label)
            item.setData(QtCore.Qt.UserRole, ds.id)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            checked = current_scope is None or ds.id in current_scope
            item.setCheckState(QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked)
            self.list.addItem(item)
        layout.addWidget(self.list, stretch=1)
        self.list.setEnabled(current_scope is not None)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_all_toggled(self, checked: bool) -> None:
        """Disable the per-dataset list while 'all datasets' is selected."""
        self.list.setEnabled(not checked)

    def scope(self):
        """Return the chosen scope: ``None`` for all datasets, else a set of ids."""
        if self.all_chk.isChecked():
            return None
        return {
            self.list.item(r).data(QtCore.Qt.UserRole)
            for r in range(self.list.count())
            if self.list.item(r).checkState() == QtCore.Qt.Checked
        }


class ExtractRangeDialog(QtWidgets.QDialog):
    """Split a dataset at a dragged window, or copy that window out of it."""

    def __init__(self, parent, base_label, start, end, n_pieces):
        """Build the split/copy choice.

        Args:
            parent: Parent widget.
            base_label: The source dataset's name (for the piece names / copy default).
            start: Selected window start.
            end: Selected window end.
            n_pieces: How many datasets the split would produce (2 or 3),
                depending on whether the window touches an end of the data.
        """
        super().__init__(parent)
        self.setWindowTitle("Split / extract")
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(
            QtWidgets.QLabel(
                f"Selected window: {start:%Y-%m-%d %H:%M:%S} – {end:%H:%M:%S}."
            )
        )

        # Tick boxes (in an exclusive group) rather than radio buttons: the small
        # radio dot was easy to miss, so it wasn't obvious these were choices.
        self.split_radio = QtWidgets.QCheckBox(
            f"Split into {n_pieces} datasets and remove '{base_label}'"
        )
        self.split_radio.setToolTip(
            "Cut the dataset at the window edges: the data before the window, "
            "the window itself, and the data after it each become a new dataset "
            "(only the non-empty pieces). The original is removed."
        )
        self.copy_radio = QtWidgets.QCheckBox(
            "Copy the window to a new dataset (keep the original)"
        )
        self._choice_group = QtWidgets.QButtonGroup(self)
        self._choice_group.setExclusive(True)
        self._choice_group.addButton(self.split_radio)
        self._choice_group.addButton(self.copy_radio)
        self.split_radio.setChecked(True)
        layout.addWidget(self.split_radio)
        layout.addWidget(self.copy_radio)

        form = QtWidgets.QFormLayout()
        self.label_edit = QtWidgets.QLineEdit(
            f"{base_label} [{start:%H:%M}–{end:%H:%M}]"
        )
        self.label_row = QtWidgets.QLabel("New dataset name:")
        form.addRow(self.label_row, self.label_edit)
        layout.addLayout(form)
        # The name field only applies to the copy option.
        self.copy_radio.toggled.connect(self._on_copy_toggled)
        self._on_copy_toggled(False)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_copy_toggled(self, checked: bool) -> None:
        """Enable the name field only when 'copy' is selected."""
        self.label_edit.setEnabled(checked)
        self.label_row.setEnabled(checked)

    def result(self):
        """Return ``(mode, label)`` — mode is ``"split"`` or ``"copy"``."""
        if self.split_radio.isChecked():
            return "split", None
        return "copy", self.label_edit.text().strip()


class TimeSeriesTab(_PlotTab):
    """Plot a selectable column over time and mark activities by dragging."""

    export_tag = "timeseries"

    def __init__(self, main):
        """Build the series selector, view controls, plot and activities panel."""
        super().__init__(main, nrows=1)

        self.column = QtWidgets.QComboBox()
        # Changing the series should rescale; toggles/caps preserve the view.
        self.column.currentIndexChanged.connect(lambda: self.refresh(reset_view=True))
        self.controls.addWidget(QtWidgets.QLabel("Series:"))
        self.controls.addWidget(self.column)

        self.log_y = QtWidgets.QCheckBox("Log Y")
        self.log_y.stateChanged.connect(lambda: self.refresh(reset_view=False))
        self.controls.addWidget(self.log_y)

        self.controls.addWidget(QtWidgets.QLabel("Y min:"))
        self.ymin = QtWidgets.QLineEdit()
        self.ymin.setPlaceholderText("auto")
        self.ymin.setFixedWidth(70)
        self.ymin.editingFinished.connect(lambda: self.refresh(reset_view=False))
        self.controls.addWidget(self.ymin)

        self.controls.addWidget(QtWidgets.QLabel("Y max:"))
        self.ymax = QtWidgets.QLineEdit()
        self.ymax.setPlaceholderText("auto")
        self.ymax.setFixedWidth(70)
        self.ymax.editingFinished.connect(lambda: self.refresh(reset_view=False))
        self.controls.addWidget(self.ymax)

        self.show_acts = QtWidgets.QCheckBox("Show activities")
        self.show_acts.setChecked(True)
        self.show_acts.stateChanged.connect(lambda: self.refresh(reset_view=False))
        self.controls.addWidget(self.show_acts)

        # Concentration-threshold (e.g. OEL) overlay. State lives on the project
        # so it survives tab rebuilds and is saved with the project.
        self.threshold = ThresholdControls(limits_provider=exposure_limits.active_list)
        self.threshold.set_state(self.main.project.plot_thresholds.get(self.export_tag))
        self.threshold.changed.connect(self._on_threshold_changed)
        self.controls.addWidget(self.threshold)

        self.controls.addStretch(1)
        self.controls.addWidget(self.save_btn)

        # View bookkeeping: preserve zoom/pan across non-rescaling refreshes.
        self._key = None
        self._has_drawn = False
        # Identity of the object whose columns currently populate the selector,
        # so the series list re-syncs when the active dataset changes.
        self._cols_obj = None

        # Mark-task toggle: a button that stays visually pressed while marking.
        self.mark_mode = QtWidgets.QPushButton("Mark activities")
        self.mark_mode.setObjectName("toggle")
        self.mark_mode.setCheckable(True)
        self.mark_mode.setToolTip(
            "Toggle marking on, then drag across the plot to add a task period."
        )
        self.mark_mode.toggled.connect(self._toggle_mark_mode)

        # Extract-range toggle: drag a window to split it into a new dataset.
        self.extract_mode = QtWidgets.QPushButton("Extract range")
        self.extract_mode.setObjectName("toggle")
        self.extract_mode.setCheckable(True)
        self.extract_mode.setToolTip(
            "Toggle on, then drag across the plot to copy that time window into a "
            "new dataset (optionally removing it from this one)."
        )
        self.extract_mode.toggled.connect(self._toggle_extract_mode)

        # Activities side panel (mark toggle + list + edit + delete).
        self.act_list = QtWidgets.QListWidget()
        self.act_list.itemDoubleClicked.connect(lambda _item: self._edit_selected())
        self.scope_btn = QtWidgets.QPushButton("Applies to…")
        self.scope_btn.setToolTip(
            "Choose which datasets the selected activity applies to (all "
            "datasets, or a chosen subset)."
        )
        self.scope_btn.clicked.connect(self._scope_selected)
        self.edit_btn = QtWidgets.QPushButton("Edit selected activity")
        self.edit_btn.clicked.connect(self._edit_selected)
        self.rename_btn = QtWidgets.QPushButton("Rename selected activity")
        self.rename_btn.clicked.connect(self._rename_selected)
        self.del_btn = QtWidgets.QPushButton("Delete selected activity")
        self.del_btn.clicked.connect(self._delete_selected)
        self.color_btn = QtWidgets.QPushButton("Colour selected activity…")
        self.color_btn.setToolTip(
            "Pick the colour this activity is shaded with, everywhere it is "
            "plotted. Without a pick it takes the next free colour from the "
            "shared palette. Saved with the project."
        )
        self.color_btn.clicked.connect(self._color_selected)
        self.combine_btn = QtWidgets.QPushButton("Combine activities…")
        self.combine_btn.setToolTip(
            "Build a new activity from two or more existing ones — every period "
            "of any of them (union), or only where they overlap (intersection). "
            "The originals are kept."
        )
        self.combine_btn.clicked.connect(self._combine_activities)
        self.copy_all_btn = QtWidgets.QPushButton("Copy all periods")
        self.copy_all_btn.setToolTip(
            "Copy every activity's periods to the clipboard as Activity / Start / "
            "End columns — e.g. to paste into Excel or a report."
        )
        self.copy_all_btn.clicked.connect(self._copy_all_periods)
        self.from_list_btn = QtWidgets.QPushButton("New activity from a list…")
        self.from_list_btn.setToolTip(
            "Create an activity — or add to one — from start/end times on the "
            "clipboard, e.g. two columns copied from Excel."
        )
        self.from_list_btn.clicked.connect(self._new_from_list)
        side = QtWidgets.QVBoxLayout()
        side.addWidget(QtWidgets.QLabel("Activities:"))
        side.addWidget(self.act_list, stretch=1)
        side.addWidget(self.mark_mode)
        side.addWidget(self.from_list_btn)
        # The Extract-range toggle now lives in the Data adjustments box (see
        # attach_adjust_controls), a more logical home than the activities panel.
        side.addWidget(self.scope_btn)
        side.addWidget(self.edit_btn)
        side.addWidget(self.rename_btn)
        side.addWidget(self.del_btn)
        side.addWidget(self.color_btn)
        side.addWidget(self.combine_btn)
        side.addWidget(self.copy_all_btn)
        hint = QtWidgets.QLabel(
            "Tip: click 'Mark activities', then drag across the plot to add a "
            "task period (pick an existing task name to add another occurrence). "
            "New tasks apply to the active dataset only — use 'Applies to…' to "
            "share them. Double-click a task to edit its periods, or to paste a "
            "list of them."
        )
        hint.setWordWrap(True)
        side.addWidget(hint)

        # Two panes split by a draggable divider: a left pane holding the
        # (compact) data-adjustments box — attached later via
        # :meth:`attach_adjust_controls`, which inserts into ``self._left_col`` —
        # plus the view controls, toolbar and plot; and a resizable activities
        # panel on the right.
        side_widget = QtWidgets.QWidget()
        side_widget.setLayout(side)
        self._split_with_side(side_widget, sizes=(880, 280))

        self.ax = self.figure.add_subplot(111)
        self._span = SpanSelector(
            self.ax,
            self._on_span,
            "horizontal",
            useblit=True,
            props=dict(alpha=0.25, facecolor="tab:red"),
            button=1,
        )
        self._span.set_active(False)

        # Shift + drag marks several regions for one task (GitHub #44): they
        # are shaded while pending, and releasing Shift names them all at once.
        self._pending_spans: list = []
        self._pending_patches: list = []
        self._shift_poll = QtCore.QTimer(self)
        self._shift_poll.setInterval(100)
        self._shift_poll.timeout.connect(self._poll_shift)
        self.canvas.mpl_connect("key_press_event", self._on_key)

    def attach_adjust_controls(self, adjust_box) -> None:
        """Embed the shared "Data adjustments" box atop the left column.

        The box is built and owned by :class:`MainWindow` (so its handlers can
        operate on the loaded object), but lives inside this tab so that data
        adjustments happen where the data is shown. The Extract-range toggle is
        hosted in the box too (its drag still acts on this tab's plot).
        """
        self._left_col.insertWidget(0, adjust_box)
        adjust_box.attach_extract_button(self.extract_mode)

    # -- behaviour ---------------------------------------------------------
    def _toggle_mark_mode(self) -> None:
        """Enter or leave task-marking mode (toggles the span selector)."""
        active = self.mark_mode.isChecked()
        # Reflect state in the button label ("Mark activities" -> "Marking").
        self.mark_mode.setText("Marking" if active else "Mark activities")
        if active:
            self._set_toggle(self.extract_mode, False)  # the two modes are exclusive
        else:
            self._discard_pending()
        self._sync_span_active()

    def _toggle_extract_mode(self) -> None:
        """Enter or leave extract-range mode (toggles the span selector)."""
        active = self.extract_mode.isChecked()
        self.extract_mode.setText("Extracting" if active else "Extract range")
        if active:
            self._set_toggle(self.mark_mode, False)
        self._sync_span_active()

    def _set_toggle(self, button, checked: bool) -> None:
        """Set a toggle button's state without re-firing its handler."""
        button.blockSignals(True)
        button.setChecked(checked)
        button.setText(
            {self.mark_mode: "Mark activities", self.extract_mode: "Extract range"}[
                button
            ]
        )
        button.blockSignals(False)

    def _sync_span_active(self) -> None:
        """Activate the span selector while either drag-mode is on."""
        active = self.mark_mode.isChecked() or self.extract_mode.isChecked()
        self._span.set_active(active)
        # Deactivate any active toolbar pan/zoom so it doesn't grab the drag.
        if active and self.toolbar.mode:
            mode = str(self.toolbar.mode)
            if "pan" in mode:
                self.toolbar.pan()  # toggles pan off
            elif "zoom" in mode:
                self.toolbar.zoom()  # toggles zoom off

    def _on_span(self, xmin: float, xmax: float) -> None:
        """Dispatch a dragged span to activity-marking or window-extraction."""
        if self.obj is None or xmax <= xmin:
            return
        if self.extract_mode.isChecked():
            self._extract_span(xmin, xmax)
            return
        if not self.mark_mode.isChecked():
            return
        # SpanSelector gives Matplotlib date floats (tz-aware UTC); strip tz so
        # the comparison against the naive time index in mark_activities works.
        start = pd.Timestamp(mdates.num2date(xmin)).tz_localize(None)
        end = pd.Timestamp(mdates.num2date(xmax)).tz_localize(None)

        # With Shift held, collect the region and wait for more; a plain drag
        # (with regions pending) ends the batch with this region included.
        self._pending_spans.append((start, end))
        if self._shift_down():
            self._pending_patches.append(
                self.ax.axvspan(start, end, color="tab:red", alpha=0.18, lw=0)
            )
            self.canvas.draw_idle()
            self._shift_poll.start()
            return
        self._finish_pending()

    @staticmethod
    def _shift_down() -> bool:
        """True while Shift is physically held (queried, not from an event)."""
        mods = QtWidgets.QApplication.queryKeyboardModifiers()
        return bool(mods & QtCore.Qt.ShiftModifier)

    def _poll_shift(self) -> None:
        """Name the pending regions once Shift is released."""
        if not self._shift_down():
            self._finish_pending()

    def _on_key(self, event) -> None:
        """Esc discards regions still waiting for a name."""
        if event.key == "escape" and self._pending_spans:
            self._discard_pending()

    def _discard_pending(self) -> None:
        """Forget the pending Shift-marked regions and remove their shading."""
        self._shift_poll.stop()
        self._pending_spans = []
        for patch in self._pending_patches:
            try:
                patch.remove()
            except (ValueError, NotImplementedError):
                pass  # already gone with an axis redraw
        self._pending_patches = []
        self.canvas.draw_idle()

    def _finish_pending(self) -> None:
        """Ask once for a task name and mark every pending region with it."""
        spans = list(self._pending_spans)
        self._discard_pending()
        if not spans:
            return
        # Offer existing tasks (pick one to add another occurrence) plus a new
        # default name. The combo is editable so a brand-new name can be typed.
        existing = self.main.project.user_activities()
        default = f"Task {len(existing) + 1}"
        items = existing + [default]
        what = "this region" if len(spans) == 1 else f"these {len(spans)} regions"
        name, ok = QtWidgets.QInputDialog.getItem(
            self,
            "Mark task",
            f"Pick an existing task to add {what} to, or type a new name:",
            items,
            len(items) - 1,  # preselect the new default
            True,  # editable
        )
        if not ok or not name.strip():
            return
        # A brand-new task applies to the active dataset only (scope it wider
        # later via 'Applies to…'); adding an occurrence to an existing task
        # keeps that task's current scope.
        active_id = self.main.project.active_id
        scope = {active_id} if active_id is not None else None
        self.main.project.add_activity_periods(name.strip(), spans, scope=scope)
        # Keep the current zoom/pan so the view does not snap back after marking.
        self.main.refresh_all(reset_view=False)

    def _extract_span(self, xmin: float, xmax: float) -> None:
        """Prompt, then split the dataset at the window or copy the window out."""
        active = self.main.project.active
        if active is None:
            return
        start = pd.Timestamp(mdates.num2date(xmin)).tz_localize(None)
        end = pd.Timestamp(mdates.num2date(xmax)).tz_localize(None)
        # How many pieces a split yields: the window plus any data before/after it.
        t = active.obj.time
        n_pieces = 1 + int(t.min() < start) + int(t.max() > end)
        dlg = ExtractRangeDialog(self, active.label, start, end, n_pieces)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        mode, label = dlg.result()
        if mode == "copy" and not label:
            return
        # These rebuild the tab set (destroying this tab), so run them after the
        # current canvas event returns rather than mid-callback.
        main, ds_id = self.main, active.id
        if mode == "split":
            QtCore.QTimer.singleShot(0, lambda: main.split_dataset(ds_id, start, end))
        else:
            QtCore.QTimer.singleShot(
                0, lambda: main.copy_window(ds_id, start, end, label)
            )

    def _on_threshold_changed(self) -> None:
        """Persist the threshold overlay state and redraw (keeping the view)."""
        self.main.project.plot_thresholds[self.export_tag] = self.threshold.state()
        self.refresh(reset_view=False)

    def _selected_activity(self) -> str | None:
        """Name of the selected activity (from the item's stored name), or None."""
        item = self.act_list.currentItem()
        return None if item is None else item.data(QtCore.Qt.UserRole)

    def _delete_selected(self) -> None:
        """Delete the selected activity across every dataset."""
        name = self._selected_activity()
        if name is None:
            return
        # Deleting a task removes it from every dataset in the project.
        self.main.project.delete_activity(name)
        self.main.refresh_all(reset_view=False)

    def _color_selected(self) -> None:
        """Pin (or clear) the selected activity's shading colour."""
        name = self._selected_activity()
        if not name:
            return
        proj = self.main.project
        current = proj.activity_colors.get(name) or mcolors.to_hex(
            _shading.activity_colors(proj.activities).get(name, "#888888")
        )
        chosen = QtWidgets.QColorDialog.getColor(
            QtGui.QColor(current), self, f"Colour for {name}"
        )
        if not chosen.isValid():
            return
        proj.set_activity_color(name, chosen.name())
        self._sync_activities()
        self.main.refresh_all()

    def _combine_activities(self) -> None:
        """Create a new activity from the union/intersection of existing ones."""
        proj = self.main.project
        names = proj.user_activities()
        if len(names) < 2:
            QtWidgets.QMessageBox.information(
                self, "Combine activities", "Mark at least two activities first."
            )
            return
        dlg = CombineActivitiesDialog(self, names)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        new_name = dlg.name.text().strip()
        if not new_name:
            QtWidgets.QMessageBox.warning(
                self, "Combine activities", "Give the combined activity a name."
            )
            return
        try:
            periods = proj.combine_activities(
                dlg.selected(), new_name, dlg.mode.currentData()
            )
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Combine activities", str(exc))
            return
        if not periods:
            QtWidgets.QMessageBox.information(
                self,
                "Combine activities",
                f"'{new_name}' was created but covers no time — the chosen "
                "activities never overlap.",
            )
        if dlg.delete_sources.isChecked():
            for name in dlg.selected():
                proj.delete_activity(name)
        self._sync_activities()
        self.main.refresh_all()

    def _rename_selected(self) -> None:
        """Prompt for a new name and rename the selected activity/task."""
        old_name = self._selected_activity()
        if old_name is None:
            return
        new_name, ok = QtWidgets.QInputDialog.getText(
            self, "Rename task", "New name:", QtWidgets.QLineEdit.Normal, old_name
        )
        new_name = new_name.strip()
        if not ok or not new_name or new_name == old_name:
            return
        try:
            self.main.project.rename_activity(old_name, new_name)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Rename failed", str(exc))
            return
        self.main.refresh_all(reset_view=False)

    def _copy_all_periods(self) -> None:
        """Copy every activity's periods as Activity/Start/End columns."""
        activities = self.main.project.activities
        QtWidgets.QApplication.clipboard().setText(
            period_text.format_activities(activities)
        )
        n = sum(len(p) for p in activities.values())
        self.main.statusBar().showMessage(
            f"Copied {n} period(s) of {len(activities)} activity(ies) to the "
            "clipboard.",
            5000,
        )

    def _scope_selected(self) -> None:
        """Edit which datasets the selected activity applies to."""
        name = self._selected_activity()
        if name is None:
            return
        proj = self.main.project
        dlg = ActivityScopeDialog(self, name, proj.datasets, proj.activity_scope(name))
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        proj.set_activity_scope(name, dlg.scope())
        self.main.refresh_all(reset_view=False)

    def _edit_selected(self) -> None:
        """Open the period editor for the selected activity."""
        name = self._selected_activity()
        if name is None:
            return
        self._edit_periods(name)

    def _new_from_list(self) -> None:
        """Create an activity, or add to one, from periods on the clipboard."""
        if self.obj is None:
            return
        text = QtWidgets.QApplication.clipboard().text()
        span = (pd.Timestamp(self.obj.time.min()), pd.Timestamp(self.obj.time.max()))
        if not period_text.parse_periods(text, *span).periods:
            QtWidgets.QMessageBox.information(
                self,
                "Activity from a list",
                "No start/end pairs found on the clipboard. Copy two columns — "
                "start and end times, e.g. from Excel — then try again.",
            )
            return
        existing = self.main.project.user_activities()
        default = f"Task {len(existing) + 1}"
        items = existing + [default]
        name, ok = QtWidgets.QInputDialog.getItem(
            self,
            "Activity from a list",
            "Add the pasted periods to an existing task, or type a new name:",
            items,
            len(items) - 1,  # preselect the new default
            True,  # editable
        )
        if ok and name.strip():
            self._edit_periods(name.strip(), paste=True)

    def _edit_periods(self, name: str, paste: bool = False) -> None:
        """Open the period editor for ``name`` (optionally pasting first).

        A task that does not exist yet is created when the dialog is accepted
        with at least one period; like a marked task, it applies to the active
        dataset only.
        """
        proj = self.main.project
        # Periods live on the project registry (the active dataset may be out of
        # this task's scope and so not carry it), keyed by task name.
        periods = list(proj.activities.get(name, []))
        tmin = pd.Timestamp(self.obj.time.min())
        tmax = pd.Timestamp(self.obj.time.max())
        dlg = ActivityEditorDialog(self, name, periods, tmin, tmax)
        if paste:
            dlg._paste()
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        edited = dlg.periods()
        if name not in proj.activities and not edited:
            return
        active_id = proj.active_id
        scope = {active_id} if active_id is not None else None
        # Replace the task's periods across its in-scope datasets.
        proj.set_activity_periods(name, edited, scope=scope)
        self.main.refresh_all(reset_view=False)

    # -- rendering ---------------------------------------------------------
    def _sync_columns(self) -> None:
        """Rebuild the series selector, preserving the selection.

        The core channels (total + primary data columns, plus the dM/dS/dV
        totals for size-resolved data) are listed first; the many extra
        housekeeping columns some instruments expose are tucked behind a
        labelled, non-selectable "Extra" header so they don't overwhelm the
        picker.
        """
        self.column.blockSignals(True)
        current = self.column.currentData()
        self.column.clear()
        standard, extra = helpers.grouped_columns(self.obj)
        for label, kind, name in standard:
            self.column.addItem(label, userData=(kind, name))
        # For size-resolved data, offer the mass/surface/volume concentration too
        # (the old top-bar dtype control was removed). The dN total is the plain
        # "Total concentration" entry above.
        if helpers.is_2d(self.obj):
            for basis in ("dM", "dS", "dV"):
                self.column.addItem(
                    helpers.BASIS_QUANTITY[basis], userData=("dtype", basis)
                )
        if extra:
            self._add_column_header(f"── Extra: {self.obj.instrument} ──")
            for label, kind, name in extra:
                self.column.addItem(label, userData=(kind, name))
        # Restore previous selection if still present.
        if current is not None:
            idx = self.column.findData(current)
            if idx >= 0:
                self.column.setCurrentIndex(idx)
        self.column.blockSignals(False)

    def _add_column_header(self, text: str) -> None:
        """Add a non-selectable section header to the series combo."""
        self.column.addItem(text)
        item = self.column.model().item(self.column.count() - 1)
        if item is not None:
            item.setEnabled(False)

    def _sync_activities(self) -> None:
        """Refresh the activities list from the project, annotating each scope.

        Lists *all* project tasks (not just those on the active dataset), each
        labelled with the datasets it applies to, so scoped tasks can be seen
        and managed from any dataset.
        """
        proj = self.main.project
        selected = self._selected_activity()
        colors = _shading.activity_colors(proj.activities, proj.activity_colors)
        self.act_list.clear()
        for name in proj.user_activities():
            scope = proj.activity_scope(name)
            if scope is None:
                suffix = "all datasets"
            else:
                labels = [d.label for d in proj.datasets if d.id in scope]
                suffix = ", ".join(labels) if labels else "no datasets"
            item = QtWidgets.QListWidgetItem(f"{name}  —  {suffix}")
            item.setData(QtCore.Qt.UserRole, name)
            # A colour swatch, so the list reads against the shaded plot.
            swatch = colors.get(name)
            if swatch is not None:
                item.setIcon(_color_icon(mcolors.to_hex(swatch)))
            self.act_list.addItem(item)
            if name == selected:
                item.setSelected(True)
                self.act_list.setCurrentItem(item)

    def _cap(self, edit) -> float | None:
        """Parse a Y-axis cap field, returning None when blank or invalid."""
        return parse_number(edit.text())

    def _plot_on(self, ax) -> None:
        """Draw the currently selected series onto ``ax`` (no view/cap logic)."""
        kind, name = self.column.currentData() or ("total", helpers.TOTAL)
        if kind == "dtype":
            # Total concentration on a converted basis (dM/dS/dV): the shared
            # cache converts the loaded object (kept dN) once; we only read the
            # recomputed total, so the read-only cached view is fine to use.
            conv, unit = self._converted_active(name)
            series = conv.total_concentration
            quantity = helpers.BASIS_QUANTITY.get(name, helpers.base_dtype(conv.dtype))
            ylabel = f"{quantity}, {unit}".strip(", ")
            metric = quantity
        elif kind == "total":
            # Name the primary series by its measured quantity (e.g. "Cl₂") so a
            # gas/BC dataset is not mislabelled as a generic "Total concentration".
            series = helpers.series_for(self.obj, kind, name)
            mname, unit = helpers.measurement_label(self.obj)
            ylabel = f"{mname}, {unit}".strip(", ")
            metric = str(getattr(series, "name", None) or mname)
        else:
            # A named data/extra channel: label it by the column's own name
            # (as the Overlay and Decay panes do), not the object's primary
            # dtype. Append a unit only when the column genuinely has one — a
            # data channel carries a reliable per-column unit (e.g. a
            # Partector's "Flow" → l/min), whereas an extra housekeeping column
            # has none, so the object's scalar dtype/unit describe the *primary*
            # series and appending them would mislabel e.g. a temperature
            # channel as "dN, cm⁻³".
            series = helpers.series_for(self.obj, kind, name)
            unit = helpers.column_unit(self.obj, name)
            ylabel = str(name) if unit is None else f"{name}, {unit}".strip(", ")
            metric = str(name)

        # Draw the line in the active dataset's stable colour so the same
        # instrument reads the same across the single-dataset panes.
        ds = self.main.project.active
        color = (ds.color if ds is not None else None) or None

        ax.clear()
        ax.plot(series.index, series.to_numpy(), lw=1.5, color=color)

        ax.set_xlabel("Time")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(mdates.AutoDateLocator())
        )
        if self.log_y.isChecked():
            ax.set_yscale("log")
        if self.show_acts.isChecked():
            helpers.shade_activities(
                ax, self.obj, colors=self.main.project.activity_colors
            )
        # Threshold / exposure-limit lines drawn last so they sit on top of the
        # data and shading; linked limits are converted to this series' unit
        # and checked against its size fraction.
        lines = self.threshold.threshold_lines(
            unit, [(metric, exposure_limits.series_size_cut(self.obj, metric))]
        )
        helpers.draw_thresholds(ax, lines, self.threshold.warning)

    def refresh(self, reset_view: bool | None = None) -> None:
        """Redraw the selected series and re-sync the selectors.

        Args:
            reset_view: Autoscale when True; preserve the current zoom/pan when
                False. Defaults to the window's pending reset-view flag.
        """
        if self.obj is None:
            return
        if reset_view is None:
            reset_view = getattr(self.main, "_reset_view", True)
        # Re-sync the series list when first shown or when the active dataset
        # (and hence the available columns) has changed.
        if self.column.count() == 0 or self._cols_obj is not self.obj:
            self._sync_columns()
            self._cols_obj = self.obj
        self._sync_activities()

        kind, name = self.column.currentData() or ("total", helpers.TOTAL)
        # Decide whether to keep the existing view: same series, already drawn,
        # and the caller did not request a rescale.
        key = (kind, name)
        preserve = (not reset_view) and self._has_drawn and key == self._key
        prev_xlim = self.ax.get_xlim() if preserve else None
        prev_ylim = self.ax.get_ylim() if preserve else None

        try:
            self._plot_on(self.ax)
        except Exception:
            # Recover cleanly: show a plain-language note and reset the draw
            # state so switching series/dataset redraws normally (the message is
            # painted on self.ax, which stays attached — see _show_message).
            self._has_drawn = False
            self._key = None
            self._show_message(
                "This series can't be plotted — it has no numeric values to "
                "show. Pick another series."
            )
            return

        # Restore the previous view, then apply any explicit Y caps on top.
        if preserve and prev_xlim is not None:
            self.ax.set_xlim(prev_xlim)
            self.ax.set_ylim(prev_ylim)
        else:
            self._sync_toolbar_home()
        ymin, ymax = self._cap(self.ymin), self._cap(self.ymax)
        if ymin is not None or ymax is not None:
            self.ax.set_ylim(bottom=ymin, top=ymax)

        self._key = key
        self._has_drawn = True
        self.canvas.draw_idle()

    def current_time_xlim(self):
        """Time-axis limits as date numbers, or None."""
        if self._has_drawn and self.ax.has_data():
            return self.ax.get_xlim()
        return None
