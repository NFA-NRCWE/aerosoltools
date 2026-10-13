"""Calibrating across distribution types (GitHub #41, part b).

The gain is then a conversion between two quantities rather than a correction
of one instrument towards another, so the result is saved as a new parameter
and the relation it expresses is recorded with the calibration.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from aerosoltools import load_ns_file, load_ops_file
from aerosoltools.intercomparison import apply_calibration, fit_calibration

_DATA = os.path.join(os.path.dirname(__file__), "data")


@pytest.fixture(scope="module")
def pair():
    a = load_ns_file(os.path.join(_DATA, "Combine_example_NS.csv"))
    b = load_ns_file(os.path.join(_DATA, "Correlation_example_NS2.csv"))
    return a, b


def _fit(a, b, **kw):
    return fit_calibration(a, b, match="nearest", tolerance="30s", **kw)


def test_the_relation_is_recorded(pair):
    a, b = pair
    model = _fit(a, b)

    assert model.target_parameter == "Total_conc"
    assert model.reference_parameter == "Total_conc"
    assert model.target_dtype and model.reference_dtype
    assert model.target_unit in model.unit_relation
    assert "->" in model.unit_relation
    # ... and it survives the round trip an exported calibration takes.
    assert model.to_dict()["unit_relation"] == model.unit_relation
    assert model.to_dict()["crosses_dtype"] is False


def test_same_dtype_still_overwrites(pair):
    a, b = pair
    model = _fit(a, b)
    assert model.result_column is None
    assert model.crosses_dtype is False

    before = a.data["Total_conc"].to_numpy(float)
    out = apply_calibration(a, model)
    after = out.data["Total_conc"].to_numpy(float)

    assert not np.allclose(before, after, equal_nan=True)  # corrected in place
    assert model.gains[0] != pytest.approx(1.0)


def test_a_result_column_keeps_the_original(pair):
    a, b = pair
    model = _fit(a, b, result_column="BC-equivalent")

    before = a.data["Total_conc"].to_numpy(float)
    out = apply_calibration(a, model)

    # The measured parameter is untouched...
    assert np.allclose(out.data["Total_conc"].to_numpy(float), before, equal_nan=True)
    # ... and the calibrated values arrive as a new quantity.
    assert "BC-equivalent" in out.extra_data.columns
    got = out.extra_data["BC-equivalent"].to_numpy(float)
    expected = before * model.gains[0] + (
        model.offsets[0] if model.include_offset else 0.0
    )
    finite = np.isfinite(got) & np.isfinite(expected)
    assert finite.any()
    assert np.allclose(got[finite], np.clip(expected, 0.0, None)[finite])

    assert out.metadata["calibration"]["result_column"] == "BC-equivalent"


def test_crossing_dtypes_is_allowed_but_warned_about():
    """It used to be refused outright; it is a real thing to want (#41)."""
    ops = load_ops_file(os.path.join(_DATA, "Sample_OPS.csv"))
    mass = ops.dtype_converter("dM", False)

    with pytest.warns(UserWarning, match="Calibrating across units"):
        model = _fit(ops, mass, result_column="Mass-equivalent")

    assert model.crosses_dtype is True
    assert "dN" in model.unit_relation and "dM" in model.unit_relation
    assert "cm⁻³" in model.unit_relation and "µg/m³" in model.unit_relation
    assert model.to_dict()["crosses_dtype"] is True

    out = apply_calibration(ops, model)
    assert "Mass-equivalent" in out.extra_data.columns
    assert np.allclose(
        out.data["Total_conc"].to_numpy(float),
        ops.data["Total_conc"].to_numpy(float),
        equal_nan=True,
    )


def test_the_dialog_warns_and_defaults_to_a_new_column():
    pytest.importorskip("PyQt5")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from aerosoltools.gui.app.main_window import MainWindow
    from aerosoltools.gui.logic.calibration import CalibrationDialog
    from aerosoltools.gui.qt import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = MainWindow()
    win.load_file(
        os.path.join(_DATA, "Combine_example_NS.csv"), instrument="NanoScan (NS)"
    )
    win.load_file(
        os.path.join(_DATA, "Correlation_example_NS2.csv"), instrument="NanoScan (NS)"
    )
    a, b = win.project.datasets
    align = {"match": "nearest", "tolerance": "30s"}

    # Matching dtypes: no warning, and the parameter is overwritten as before.
    same = CalibrationDialog(None, a, b, align)
    assert not same.dtype_warning.text()
    assert not same.new_column.isChecked()
    assert same._result_column() is None

    # Mismatched: warned, and a new column is proposed rather than an overwrite.
    b.obj = b.obj.dtype_converter("dM", False)
    b.touch()
    cross = CalibrationDialog(None, a, b, align)
    assert "Different distribution types" in cross.dtype_warning.text()
    assert "dM" in cross.dtype_warning.text() and "dN" in cross.dtype_warning.text()
    assert cross.new_column.isChecked()
    assert cross._result_column()
