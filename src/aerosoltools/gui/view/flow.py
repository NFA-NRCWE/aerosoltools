"""A controls row that wraps onto more lines when the window is narrow.

Each plot pane used to put all its controls on one :class:`QHBoxLayout`,
whose minimum width is the sum of every control's: the widest panes needed
1100-1400 px, more than a laptop-sized window leaves beside the datasets
panel, so the content was made wider than the window and cut off at its right
edge (with a horizontal scrollbar). :class:`ControlsFlow` lays the same
controls out left to right and starts a new line when the next one does not
fit, so a pane is only ever as wide as its widest single control.

It keeps the row's API (``addWidget`` / ``addStretch``) so the panes need no
changes, and two habits of a row:

* a field label ("Activity:") stays on the same line as its field: a
  ``QLabel`` ending in ":" is grouped with the next widget;
* ``addStretch`` still pushes what follows (e.g. "Save plot…") to the right
  edge, of the line it ends up on.
"""

from __future__ import annotations

from ..qt import QtCore, QtWidgets


class _StretchItem(QtWidgets.QSpacerItem):
    """Marks where :meth:`ControlsFlow.addStretch` was called."""

    def __init__(self):
        super().__init__(
            0, 0, QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum
        )


class ControlsFlow(QtWidgets.QLayout):
    """Left-to-right controls that wrap onto new lines as needed.

    Args:
        parent: Optional widget to install the layout on.
        h_spacing: Gap between controls on a line (px).
        v_spacing: Gap between lines (px).
    """

    def __init__(self, parent=None, h_spacing: int = 6, v_spacing: int = 4):
        super().__init__(parent)
        self._items: list = []
        self._h = h_spacing
        self._v = v_spacing
        self._pending_label: QtWidgets.QLabel | None = None
        self.setContentsMargins(0, 0, 0, 0)

    # -- the QHBoxLayout-like API the panes use ---------------------------------
    def addWidget(self, widget, stretch: int = 0, alignment=None) -> None:  # noqa: N802
        """Add a control; a "Label:" waits to share a line with the next one.

        ``stretch`` and ``alignment`` are accepted for ``QBoxLayout``
        compatibility and ignored: each control keeps its preferred width.
        """
        if (
            type(widget) is QtWidgets.QLabel
            and widget.text().rstrip().endswith(":")
            and self._pending_label is None
        ):
            self._pending_label = widget
            return
        if self._pending_label is not None:
            label, self._pending_label = self._pending_label, None
            widget = self._pair(label, widget)
        super().addWidget(widget)

    def addStretch(self, _stretch: int = 0) -> None:  # noqa: N802 - Qt naming
        """Push the controls added after this to the right edge of their line."""
        self._flush_label()
        self.addItem(_StretchItem())

    def insertWidget(self, index: int, widget) -> None:  # noqa: N802 - Qt naming
        """Insert a control at ``index`` (as ``QBoxLayout.insertWidget``)."""
        self._flush_label()
        self.addChildWidget(widget)
        index = len(self._items) if index < 0 else min(index, len(self._items))
        self._items.insert(index, QtWidgets.QWidgetItem(widget))
        self.invalidate()

    def addSpacing(self, size: int) -> None:  # noqa: N802 - Qt naming
        """A fixed gap of ``size`` px (it may also end up at a line's start)."""
        self._flush_label()
        gap = QtWidgets.QWidget()
        gap.setFixedWidth(int(size))
        super().addWidget(gap)

    @staticmethod
    def _pair(label, widget) -> QtWidgets.QWidget:
        """A label and its field in one unbreakable box."""
        box = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(label)
        lay.addWidget(widget)
        return box

    def _flush_label(self) -> None:
        if self._pending_label is not None:
            label, self._pending_label = self._pending_label, None
            super().addWidget(label)

    # -- QLayout --------------------------------------------------------------
    def addItem(self, item) -> None:  # noqa: N802 - Qt naming
        self._items.append(item)

    def count(self) -> int:
        self._flush_label()
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802 - Qt naming
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802 - Qt naming
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):  # noqa: N802 - Qt naming
        return QtCore.Qt.Orientations(QtCore.Qt.Orientation(0))

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt naming
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt naming
        return self._layout(QtCore.QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect) -> None:  # noqa: N802 - Qt naming
        super().setGeometry(rect)
        self._layout(rect, apply=True)

    def sizeHint(self):  # noqa: N802 - Qt naming
        """All controls on one line (the preferred, unwrapped size)."""
        self._flush_label()
        width, height = 0, 0
        for item in self._visible():
            hint = item.sizeHint()
            width += hint.width() + self._h
            height = max(height, hint.height())
        m = self.contentsMargins()
        return QtCore.QSize(width + m.left() + m.right(), height + m.top() + m.bottom())

    def minimumSize(self):  # noqa: N802 - Qt naming
        """As wide as the widest single control: everything else wraps."""
        self._flush_label()
        size = QtCore.QSize()
        for item in self._visible():
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QtCore.QSize(m.left() + m.right(), m.top() + m.bottom())

    # -- placement --------------------------------------------------------------
    def _visible(self) -> list:
        return [
            it for it in self._items if isinstance(it, _StretchItem) or not it.isEmpty()
        ]

    def _layout(self, rect, apply: bool) -> int:
        """Place the items in ``rect`` (when ``apply``); return the height used."""
        m = self.contentsMargins()
        area = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        lines: list[list] = [[]]
        x = 0
        for item in self._visible():
            if isinstance(item, _StretchItem):
                lines[-1].append(item)
                continue
            w = item.sizeHint().width()
            if x > 0 and x + w > area.width():
                lines.append([])
                x = 0
            lines[-1].append(item)
            x += w + self._h
        y = area.y()
        for line in lines:
            widgets = [it for it in line if not isinstance(it, _StretchItem)]
            if not widgets:
                continue
            height = max(it.sizeHint().height() for it in widgets)
            used = sum(it.sizeHint().width() for it in widgets) + self._h * (
                len(widgets) - 1
            )
            slack = max(0, area.width() - used)
            x = area.x()
            for it in line:
                if isinstance(it, _StretchItem):
                    x += slack  # what follows goes to the right edge
                    slack = 0
                    continue
                hint = it.sizeHint()
                if apply:
                    # Vertically centred on the line, as in a row.
                    top = y + (height - hint.height()) // 2
                    it.setGeometry(QtCore.QRect(QtCore.QPoint(x, top), hint))
                x += hint.width() + self._h
            y += height + self._v
        return y - self._v - area.y() + m.top() + m.bottom()
