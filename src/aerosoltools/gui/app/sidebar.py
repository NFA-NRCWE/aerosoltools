"""Left-hand dataset sidebar for the multi-dataset GUI.

A thin presentation widget: it shows the project's datasets, lets the user pick
the active one, and exposes add / remove / rename actions via Qt signals. All
state lives in :class:`~aerosoltools.gui.project.Project`; this widget only
renders it and reports user intent back to the :class:`MainWindow`.
"""

from __future__ import annotations

import html
from typing import Dict, List, Optional

from ..qt import QtCore, QtGui, QtWidgets

_ID_ROLE = QtCore.Qt.UserRole
#: Item role holding a dataset's open attention items (GitHub #45).
_ATTENTION_ROLE = QtCore.Qt.UserRole + 1
#: The attention marker's colour and size (px).
_MARKER_COLOR = "#f2c200"
_MARKER_SIZE = 18


def _color_icon(color: Optional[str]) -> QtGui.QIcon:
    """Return a small filled-square icon in ``color`` (blank when unset)."""
    pix = QtGui.QPixmap(14, 14)
    pix.fill(QtGui.QColor(color) if color else QtGui.QColor(0, 0, 0, 0))
    return QtGui.QIcon(pix)


def _attention_tooltip(items) -> str:
    """Hover text for the marker: the open items, and how to act on them."""
    n = len(items)
    rows = "".join(f"<br>• {html.escape(item.text)}" for item in items)
    plural = "s" if n > 1 else ""
    return (
        f"<b>{n} open item{plural}</b>{rows}"
        "<br><i>Click the marker to go to or dismiss an item.</i>"
    )


class _AttentionDelegate(QtWidgets.QStyledItemDelegate):
    """Paints the yellow "!" on a dataset with open items; reports its clicks.

    Drawn by a delegate rather than an item widget so the marker never covers
    the row: clicking anywhere else still selects the dataset, and dragging
    still reorders it.
    """

    marker_clicked = QtCore.pyqtSignal(int, QtCore.QPoint)

    @staticmethod
    def marker_rect(rect: QtCore.QRect) -> QtCore.QRect:
        """Where the marker sits in a row: top right."""
        return QtCore.QRect(
            rect.right() - _MARKER_SIZE - 8, rect.top() + 6, _MARKER_SIZE, _MARKER_SIZE
        )

    def paint(self, painter, option, index) -> None:
        """Paint the row as usual, then the marker if anything is open."""
        super().paint(painter, option, index)
        if not index.data(_ATTENTION_ROLE):
            return
        rect = self.marker_rect(option.rect)
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(_MARKER_COLOR))
        painter.drawEllipse(rect)
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#1b1b1b"))
        painter.drawText(rect, QtCore.Qt.AlignCenter, "!")
        painter.restore()

    def editorEvent(self, event, model, option, index) -> bool:  # noqa: N802
        """A click on the marker opens its pop-up instead of selecting."""
        if (
            event.type() == QtCore.QEvent.MouseButtonRelease
            and index.data(_ATTENTION_ROLE)
            and self.marker_rect(option.rect).contains(event.pos())
        ):
            anchor = self.marker_rect(option.rect).bottomRight()
            self.marker_clicked.emit(int(index.data(_ID_ROLE)), anchor)
            return True
        return super().editorEvent(event, model, option, index)

    def helpEvent(self, event, view, option, index) -> bool:  # noqa: N802
        """Hovering the marker lists the open items."""
        items = index.data(_ATTENTION_ROLE)
        if items and self.marker_rect(option.rect).contains(event.pos()):
            QtWidgets.QToolTip.showText(
                event.globalPos(), _attention_tooltip(items), view
            )
            return True
        return super().helpEvent(event, view, option, index)


class AttentionPopup(QtWidgets.QFrame):
    """The marker's pop-up: one row per open item, with Go to and Dismiss."""

    def __init__(self, label: str, items, on_goto, on_dismiss, parent=None):
        """Build the rows; the callbacks get the item and close the pop-up."""
        super().__init__(parent, QtCore.Qt.Popup)
        self.setObjectName("attentionPopup")
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        lay.addWidget(QtWidgets.QLabel(f"<b>{html.escape(label)}</b> — open items"))
        for item in items:
            row = QtWidgets.QHBoxLayout()
            text = QtWidgets.QLabel(item.text)
            text.setWordWrap(True)
            text.setMinimumWidth(300)
            row.addWidget(text, 1)
            go = QtWidgets.QPushButton(f"Go to {item.goto}")
            go.clicked.connect(lambda _c=False, it=item: self._act(on_goto, it))
            dismiss = QtWidgets.QPushButton("Dismiss")
            dismiss.setToolTip(
                "Hide this item: you have checked it, or it does not apply. "
                "Nothing is changed in the data."
            )
            dismiss.clicked.connect(lambda _c=False, it=item: self._act(on_dismiss, it))
            row.addWidget(go, 0, QtCore.Qt.AlignTop)
            row.addWidget(dismiss, 0, QtCore.Qt.AlignTop)
            lay.addLayout(row)
        foot = QtWidgets.QLabel(
            "Items also clear on their own once addressed (correction applied, "
            "time shift applied, density set)."
        )
        foot.setWordWrap(True)
        foot.setStyleSheet("color: palette(mid);")
        lay.addWidget(foot)

    def _act(self, callback, item) -> None:
        """Run an item's action, then close."""
        self.close()
        callback(item)


class DatasetSidebar(QtWidgets.QWidget):
    """List of datasets with selection + add/remove/rename controls."""

    dataset_selected = QtCore.pyqtSignal(int)
    add_requested = QtCore.pyqtSignal()
    remove_requested = QtCore.pyqtSignal(int)
    rename_requested = QtCore.pyqtSignal(int)
    reload_requested = QtCore.pyqtSignal(int)
    join_requested = QtCore.pyqtSignal(int)
    combine_ns_ops_requested = QtCore.pyqtSignal()
    color_requested = QtCore.pyqtSignal(int)
    #: The dataset ids in their new order, after the user dragged one.
    order_changed = QtCore.pyqtSignal(list)
    #: An attention item's "Go to" (dataset id, target) and "Dismiss" (id, key).
    attention_goto = QtCore.pyqtSignal(int, str)
    attention_dismiss = QtCore.pyqtSignal(int, str)

    def __init__(self, parent=None):
        """Build the add / list / rename / remove / combine controls."""
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.add_btn = QtWidgets.QPushButton("Add file…")
        self.add_btn.setObjectName("primary")
        self.add_btn.setToolTip(
            "Import one or more data files as new datasets (Ctrl+O)."
        )
        self.add_btn.clicked.connect(self.add_requested.emit)
        layout.addWidget(self.add_btn)

        self.list = QtWidgets.QListWidget()
        self.list.setWordWrap(True)
        self.list.setUniformItemSizes(False)
        self.list.itemSelectionChanged.connect(self._on_select)
        # Drag a dataset to reorder the project (GitHub #44); the order is the
        # one every tab, legend and the saved project use.
        self.list.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        self.list.setDefaultDropAction(QtCore.Qt.MoveAction)
        self.list.setToolTip("Drag a dataset to change the order of the datasets.")
        self.list.model().rowsMoved.connect(self._emit_order)
        self._delegate = _AttentionDelegate(self.list)
        self._delegate.marker_clicked.connect(self._open_attention)
        self.list.setItemDelegate(self._delegate)
        self._popup = None
        self._labels: Dict[int, str] = {}
        layout.addWidget(self.list, stretch=1)

        # Two by two, so these buttons do not set the panel's width.
        row = QtWidgets.QGridLayout()
        row.setSpacing(6)
        self.rename_btn = QtWidgets.QPushButton("Rename")
        self.rename_btn.setToolTip("Rename the selected dataset.")
        self.rename_btn.clicked.connect(self._emit_rename)
        self.remove_btn = QtWidgets.QPushButton("Remove")
        self.remove_btn.setToolTip("Remove the selected dataset from the project.")
        self.remove_btn.clicked.connect(self._emit_remove)
        self.reload_btn = QtWidgets.QPushButton("Reload")
        self.reload_btn.setToolTip(
            "Reload the selected dataset from its source file (discards "
            "conversions, cropping and activities on it)."
        )
        self.reload_btn.clicked.connect(self._emit_reload)
        self.color_btn = QtWidgets.QPushButton("Colour…")
        self.color_btn.setToolTip(
            "Choose the plot colour for the selected dataset. The colour follows "
            "the dataset across every plot (Overlay, PSD, …)."
        )
        self.color_btn.clicked.connect(self._emit_color)
        row.addWidget(self.rename_btn, 0, 0)
        row.addWidget(self.remove_btn, 0, 1)
        row.addWidget(self.reload_btn, 1, 0)
        row.addWidget(self.color_btn, 1, 1)
        layout.addLayout(row)

        # Combine actions.
        self.join_btn = QtWidgets.QPushButton("Join same instrument")
        self.join_btn.setToolTip(
            "Merge all datasets that share the selected dataset's instrument and "
            "serial number into one continuous time series."
        )
        self.join_btn.clicked.connect(self._emit_join)
        layout.addWidget(self.join_btn)

        self.combine_btn = QtWidgets.QPushButton("Combine size ranges…")
        self.combine_btn.setToolTip(
            "Stitch two range-extending size instruments (e.g. NanoScan/FMPS + "
            "OPS/APS) into one distribution at a crossover diameter you choose."
        )
        self.combine_btn.clicked.connect(self.combine_ns_ops_requested.emit)
        layout.addWidget(self.combine_btn)

        self._update_buttons()

    # -- rendering ---------------------------------------------------------
    def set_datasets(
        self,
        datasets: List,
        active_id: Optional[int],
        attention: Optional[Dict[int, list]] = None,
    ) -> None:
        """Rebuild the list to mirror the project (without re-emitting signals).

        ``attention`` maps a dataset id to its open attention items; a dataset
        with any gets the yellow marker (GitHub #45).
        """
        attention = attention or {}
        self._labels = {ds.id: ds.label for ds in datasets}
        self.list.blockSignals(True)
        self.list.clear()
        for ds in datasets:
            item = QtWidgets.QListWidgetItem(self._describe(ds))
            item.setData(_ID_ROLE, ds.id)
            item.setData(_ATTENTION_ROLE, list(attention.get(ds.id, [])))
            item.setIcon(_color_icon(getattr(ds, "color", None)))
            self.list.addItem(item)
            if ds.id == active_id:
                item.setSelected(True)
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)
        self._update_buttons()

    @staticmethod
    def _describe(ds) -> str:
        """Return the multi-line list label for a dataset (name, instrument, span)."""
        span = ds.time_span()
        if span is not None:
            start, end = span
            if start.normalize() == end.normalize():
                when = f"{start:%Y-%m-%d %H:%M}–{end:%H:%M}"
            else:
                when = f"{start:%Y-%m-%d %H:%M} – {end:%Y-%m-%d %H:%M}"
        else:
            when = "no data"
        return f"{ds.label}\n{ds.instrument}  ·  {ds.n_points()} pts\n{when}"

    def _selected_id(self) -> Optional[int]:
        """Return the id of the selected dataset, or None."""
        item = self.list.currentItem()
        return None if item is None else int(item.data(_ID_ROLE))

    def _update_buttons(self) -> None:
        """Enable or disable the action buttons for the current selection."""
        has_sel = self.list.currentItem() is not None
        self.rename_btn.setEnabled(has_sel)
        self.remove_btn.setEnabled(has_sel)
        self.reload_btn.setEnabled(has_sel)
        self.color_btn.setEnabled(has_sel)
        self.join_btn.setEnabled(has_sel)
        self.combine_btn.setEnabled(self.list.count() >= 2)

    # -- signals -----------------------------------------------------------
    def _on_select(self) -> None:
        """Emit :attr:`dataset_selected` for the newly selected dataset."""
        self._update_buttons()
        ds_id = self._selected_id()
        if ds_id is not None:
            self.dataset_selected.emit(ds_id)

    def _emit_remove(self) -> None:
        """Emit :attr:`remove_requested` for the selected dataset."""
        ds_id = self._selected_id()
        if ds_id is not None:
            self.remove_requested.emit(ds_id)

    def _emit_rename(self) -> None:
        """Emit :attr:`rename_requested` for the selected dataset."""
        ds_id = self._selected_id()
        if ds_id is not None:
            self.rename_requested.emit(ds_id)

    def _emit_reload(self) -> None:
        """Emit :attr:`reload_requested` for the selected dataset."""
        ds_id = self._selected_id()
        if ds_id is not None:
            self.reload_requested.emit(ds_id)

    def _emit_join(self) -> None:
        """Emit :attr:`join_requested` for the selected dataset."""
        ds_id = self._selected_id()
        if ds_id is not None:
            self.join_requested.emit(ds_id)

    def _emit_color(self) -> None:
        """Emit :attr:`color_requested` for the selected dataset."""
        ds_id = self._selected_id()
        if ds_id is not None:
            self.color_requested.emit(ds_id)

    def attention_items(self, ds_id: int) -> list:
        """The open attention items shown for a dataset."""
        for row in range(self.list.count()):
            item = self.list.item(row)
            if int(item.data(_ID_ROLE)) == ds_id:
                return list(item.data(_ATTENTION_ROLE) or [])
        return []

    def _open_attention(self, ds_id: int, anchor: QtCore.QPoint) -> None:
        """Show the pop-up of a dataset's open items under its marker."""
        items = self.attention_items(ds_id)
        if not items:
            return
        self._popup = AttentionPopup(
            self._labels.get(ds_id, ""),
            items,
            on_goto=lambda it: self.attention_goto.emit(ds_id, it.goto),
            on_dismiss=lambda it: self.attention_dismiss.emit(ds_id, it.key),
            parent=self,
        )
        self._popup.move(self.list.viewport().mapToGlobal(anchor))
        self._popup.show()

    def _emit_order(self, *_args) -> None:
        """Emit :attr:`order_changed` with the ids in their dragged order."""
        ids = [
            int(self.list.item(row).data(_ID_ROLE)) for row in range(self.list.count())
        ]
        self.order_changed.emit(ids)
