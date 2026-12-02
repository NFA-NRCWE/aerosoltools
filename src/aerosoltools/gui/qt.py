"""Qt binding and Matplotlib backend setup for the aerosoltools GUI.

Importing this module configures Matplotlib to use the Qt backend bound to
PyQt5 and re-exports the Qt symbols and Matplotlib-Qt canvas/toolbar used
throughout the GUI. Centralising the imports here keeps the rest of the GUI
binding-agnostic and ensures the backend is selected exactly once.
"""

from __future__ import annotations

import os

# Force a deterministic binding/backend *before* importing the canvas, so that
# Matplotlib's qt_compat does not auto-pick a different (also-installed) binding.
os.environ.setdefault("QT_API", "PyQt5")

import matplotlib

matplotlib.use("QtAgg")

from matplotlib.backends.backend_qtagg import (  # noqa: E402
    FigureCanvasQTAgg as FigureCanvas,
)
from matplotlib.backends.backend_qtagg import (  # noqa: E402
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure  # noqa: E402
from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402


def _without_save(items):
    """Matplotlib's tool items minus "Save" (and the separator before it)."""
    kept = [item for item in items if item[0] != "Save"]
    while kept and kept[-1][0] is None:
        kept.pop()
    return kept


class NavigationToolbar(NavigationToolbar2QT):
    """Matplotlib's Qt toolbar without its own Save button.

    Plots are saved through each pane's "Save plot…" button, whose preview
    offers the light and dark export styles; the toolbar's Save wrote the
    on-screen figure as is, bypassing that.
    """

    toolitems = _without_save(NavigationToolbar2QT.toolitems)

    def save_figure(self, *args):
        """Matplotlib's save key ("s") opens the pane's "Save plot…" preview."""
        pane = self.parentWidget()
        while pane is not None:  # the pane may hold the toolbar in a splitter
            save = getattr(pane, "save_figure", None)
            if callable(save):
                save()
                return
            pane = pane.parentWidget()


__all__ = [
    "QtCore",
    "QtGui",
    "QtWidgets",
    "FigureCanvas",
    "NavigationToolbar",
    "Figure",
]
