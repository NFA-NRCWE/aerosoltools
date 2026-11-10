"""ELPI density: sizes vs the ELPI software, edges, and who may change it (#43).

The midpoints JesBL posted for one instrument at five densities (same stage set
as Sample_ELPI.txt) are the ELPI software's own. A density change in
aerosoltools reproduces them; the edges are the physical stage limits and stay
in order at high density. Only a raw-file ELPI dataset may have its density
changed in the GUI; an export keeps the density it was calculated at.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest

import aerosoltools as at

_DATA = os.path.join(os.path.dirname(__file__), "data")

# GitHub #43: the ELPI software's midpoints (nm) at each density.
DEKATI_MIDS = {
    0.2135: [18.5, 62.9, 93.3, 141.9, 219.2, 357.7, 586.2, 1023.4, 1677.4,
             2732.2, 4439.9, 6595.9, 9679.5, 15872.9],
    0.1631: [21, 78.7, 115, 171.8, 261.2, 420, 682.1, 1183, 1931.3, 3138.8,
             5093, 7560.6, 11089.8, 18178.4],
    0.1404: [22.6, 88.8, 128.7, 190.4, 287, 458.3, 740.9, 1280.9, 2087.3,
             3388.4, 5493.9, 8152.8, 11955.5, 19593.6],
    0.195: [19.3, 67.9, 100.2, 151.4, 232.6, 377.7, 616.9, 1074.5, 1758.9,
            2862.6, 4649.5, 6905.5, 10132.1, 16612.7],
    2.5: [5.6, 6.3, 10.1, 17.2, 31.1, 61.8, 121.4, 245.2, 435.7, 741.3,
          1239.8, 1869.1, 2769.7, 4578],
}  # fmt: skip


def _load(raw: bool = True):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        elpi = at.load_file(os.path.join(_DATA, "Sample_ELPI.txt"))
    if raw:  # stand in for a raw-current file of the same instrument
        elpi._meta["source_quantity"] = "raw_current_fA"
    return elpi


@pytest.mark.parametrize("density", sorted(DEKATI_MIDS))
def test_midpoints_match_the_elpi_software(density):
    elpi = _load()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        elpi.set_density(density)
    ours = np.asarray(elpi.bin_mids, dtype=float)
    theirs = np.asarray(DEKATI_MIDS[density], dtype=float)
    assert np.max(np.abs(ours[1:] / theirs[1:] - 1)) < 0.0025  # stages 2-14
    assert abs(ours[0] / theirs[0] - 1) < 0.05  # stage 1 (filter limit)
    assert np.all(np.diff(elpi.bin_edges) > 0)  # edges always in order


def test_high_density_keeps_stage_1s_midpoint_and_orders_its_edges():
    elpi = _load()
    with pytest.warns(RuntimeWarning, match="stage 1 of the ELPI has no well-defined"):
        elpi.set_density(2.5)
    assert elpi.bin_mids[0] == pytest.approx(5.6)  # the ELPI software's value
    assert list(elpi.bin_edges[:3]) == pytest.approx([3.8, 5.3, 7.4])


def test_loading_gives_physical_edges_and_the_new_warning():
    with pytest.warns(RuntimeWarning, match="sizes are as calculated by the ELPI"):
        elpi = at.load_file(os.path.join(_DATA, "Sample_ELPI.txt"))
    # The stage cut-offs at 0.14 g/cm3, not the old estimate from the midpoints
    # (18.8, 44.8, 106.9, 156.5).
    assert list(elpi.bin_edges[:4]) == pytest.approx([6.0, 77.5, 102.1, 162.6])
    assert list(elpi.bin_mids[:2]) == pytest.approx([22.6, 88.8])


def test_changing_an_exports_density_is_deprecated():
    elpi = _load(raw=False)
    with pytest.warns(DeprecationWarning, match="re-export from the Dekati"):
        elpi.set_density(1.0)
    assert elpi.metadata["density_original"] == pytest.approx(0.14)


def test_a_raw_file_changes_without_deprecation_and_records_the_original():
    elpi = _load()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        elpi.set_density(1.6)
        elpi.set_density(2.0)
    assert elpi.metadata["density_original"] == pytest.approx(0.14)


# -- GUI ------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from aerosoltools.gui.qt import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app):
    from aerosoltools.gui.app.main_window import MainWindow

    win = MainWindow()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        win.load_file(os.path.join(_DATA, "Sample_ELPI.txt"), instrument="ELPI")
        win.load_file(os.path.join(_DATA, "Sample_OPS2.txt"), instrument="OPS")
    return win


def _metadata_tab(win):
    from aerosoltools.gui.tabs.metadata import MetadataTab

    tab = win.findChildren(MetadataTab)[0]
    tab.refresh()
    return tab


def test_setting_another_datasets_density_leaves_the_elpi_alone(win):
    elpi_ds, ops_ds = win.project.datasets
    win.set_active_dataset(ops_ds.id)
    mids = list(elpi_ds.obj.bin_mids)

    win.apply_density(1.6)
    assert ops_ds.obj.density == pytest.approx(1.6)
    assert list(elpi_ds.obj.bin_mids) == mids
    assert elpi_ds.obj.density == pytest.approx(0.14)

    win.apply_density(1.8, all_datasets=True)  # all datasets skips the ELPI
    assert elpi_ds.obj.density == pytest.approx(0.14)


def test_an_elpi_exports_density_is_read_only(win):
    win.set_active_dataset(win.project.datasets[0].id)
    tab = _metadata_tab(win)
    assert not tab.density_spin.isEnabled()
    assert not tab.apply_btn.isEnabled()
    assert tab.density_spin.value() == pytest.approx(0.14)


def test_a_raw_elpi_asks_before_changing(win, monkeypatch):
    from aerosoltools.gui.qt import QtWidgets

    elpi_ds = win.project.datasets[0]
    elpi_ds.obj._meta["source_quantity"] = "raw_current_fA"
    win.set_active_dataset(elpi_ds.id)
    tab = _metadata_tab(win)
    assert tab.density_spin.isEnabled()

    answers = iter([QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes])
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "question", lambda *a, **k: next(answers)
    )
    tab.density_spin.setValue(1.6)
    tab._apply_density()  # No
    assert elpi_ds.obj.density == pytest.approx(0.14)
    tab.density_spin.setValue(1.6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab._apply_density()  # Yes
    assert elpi_ds.obj.density == pytest.approx(1.6)
    assert elpi_ds.obj.metadata["density_original"] == pytest.approx(0.14)
