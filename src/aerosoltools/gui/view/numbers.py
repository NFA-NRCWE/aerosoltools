"""Number entry: one decimal convention for the whole GUI (GitHub #44).

The app shows numbers with a decimal point regardless of the system locale (see
:func:`use_decimal_point`). A single-number text field still accepts a typed
decimal comma, since that is what a user on a comma locale types by habit; a
field holding a *list* of numbers (the PM cut-offs) keeps "," as its separator
and does not use these helpers.
"""

from __future__ import annotations

from typing import Optional

from ..qt import QtCore


def use_decimal_point() -> None:
    """Make every widget created from now on use "." as the decimal separator.

    Spin boxes otherwise follow the system locale (e.g. "1,5" on a Danish
    machine). Dates are unaffected: the date fields use fixed ISO formats.
    """
    locale = QtCore.QLocale(QtCore.QLocale.English, QtCore.QLocale.UnitedStates)
    locale.setNumberOptions(QtCore.QLocale.OmitGroupSeparator)
    QtCore.QLocale.setDefault(locale)


def normalise_decimal(text: str) -> str:
    """``text`` stripped, with a decimal comma read as a decimal point."""
    text = (text or "").strip()
    if "," in text and "." not in text:
        text = text.replace(",", ".")
    return text


def parse_number(text, default: Optional[float] = None) -> Optional[float]:
    """Parse a single-number field, accepting "1.5" or "1,5".

    Returns ``default`` when the field is blank or not a number.
    """
    text = normalise_decimal(text)
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default
