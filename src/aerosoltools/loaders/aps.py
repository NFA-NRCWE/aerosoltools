"""Loader for TSI Aerodynamic Particle Sizer (APS 3321) AIM exports."""

import numpy as np
import pandas as pd

from ..aerosol2d import Aerosol2D
from ..aerosol3d import Aerosol3d
from .support.construct import build_2d
from .support.exceptions import FileFormatError
from .support.reading import read_table, sniff

###############################################################################

# APS aerosol (sample) flow in cm³/min — used to turn "Raw Counts" exports into
# number concentration (dN/cm³ = counts / (flow · sample_time)). Verified
# against the instrument's own reported Total Conc. on the example files.
_APS_SAMPLE_FLOW_CM3_MIN = 1000.0
_AERO_SLICE = slice(4, 56)  # the 52 aerodynamic size-bin columns

# Light-scattering (side-scatter) particle range in nm. Per the APS 3321 manual,
# the optical signal spans 0.5–20 µm. The optical "channels" are equal bins of
# the raw side-scatter *intensity* (their number is the SCR setting, e.g. 16),
# NOT calibrated diameters — the instrument only calibrates the aerodynamic axis
# (SCA). We therefore assign a nominal log-spaced optical diameter over this
# range so the two axes can be compared; it is not a scatter→size calibration.
_APS_OPTICAL_RANGE_NM = (500.0, 20000.0)

#: Δlog₁₀(Dp) AIM itself uses when it writes a ``/dlogDp``-weighted export: a
#: flat 1/32 for the sized channels (the APS has 32 channels per decade) and 1/4
#: for the leading "<x" catch-all, which implies a 300 nm lower limit for it.
#: These are *not* the widths :func:`_aps_bins_nm` derives from the column
#: headers (0.0313 ± 0.0002 for the sized bins, 0.0353 for the catch-all), so a
#: normalized export has to be undone with AIM's numbers, not ours.
_AIM_DLOGDP_SIZED = 1.0 / 32.0
_AIM_DLOGDP_UNDER_RANGE = 1.0 / 4.0

#: TSI's own treatment of the leading "<x" catch-all bin. AIM's 1/4 Δlog₁₀(Dp)
#: for it implies a lower edge of 528.2 / 10**0.25 = 297.0 nm, and it uses
#: 300 nm as the bin's representative diameter when it converts to dS/dV/dM.
#: The column headers would instead put the bin at 487.0-528.2 nm with a mid of
#: 514.5 — a *sized* bin's geometry, which this one is not. We follow the
#: manufacturer (GitHub #1): the lower edge is replaced so the derived
#: Δlog₁₀(Dp) is exactly AIM's 1/4, and the mid with AIM's nominal 300 nm.
#: Nothing size-resolved uses that mid by default — see ``_sized_bins`` — so it
#: only matters where a caller explicitly opts the bin back in.
_UNDER_RANGE_EDGE_NM = 297.0
_UNDER_RANGE_MID_NM = 300.0

#: Time-base stretch for *correlated* exports: a correlated measurement takes
#: about 1.095 × the nominal sample time, which the instrument does not account
#: for, so its timestamps run progressively early (JesBL, GitHub #1). Not applied
#: unless asked for — see the ``time_scale`` argument of :func:`load_aps_file`.
APS_CORRELATED_TIME_SCALE = 1.095

#: Distribution weightings :func:`load_aps_file` accepts for ``dtype``.
_DTYPES = ("dN", "dS", "dV", "dM")
_DTYPE_UNITS = {"dN": "cm⁻³", "dS": "nm²/cm³", "dV": "nm³/cm³", "dM": "µg/m³"}


def _resolve_dtype(dtype):
    """Split a user-given ``dtype`` into ``(base, normalized)``.

    Args:
        dtype: ``None`` (assume ``"dN"``), or one of ``dN``/``dS``/``dV``/``dM``
            with an optional ``/dlogDp`` suffix. Case-insensitive.

    Returns:
        tuple: ``(base, normalized)`` — e.g. ``("dM", True)`` for
        ``"dM/dlogDp"``.

    Raises:
        ValueError: If ``dtype`` is not one of the accepted weightings.
    """
    if dtype is None:
        return "dN", False
    text = str(dtype).strip().replace(" ", "")
    base, _, suffix = text.partition("/")
    base = base[:1].lower() + base[1:].upper()  # dn -> dN, DM -> dM
    if base not in _DTYPES or (suffix and suffix.lower() != "dlogdp"):
        accepted = ", ".join(_DTYPES) + " (optionally with '/dlogDp')"
        raise ValueError(
            f"Unsupported APS dtype {dtype!r}; expected one of {accepted}."
        )
    return base, bool(suffix)


def _undo_aim_dlogdp(block, under_range):
    """Multiply a ``/dlogDp``-weighted aerodynamic block by AIM's own widths."""
    widths = np.full(block.shape[1], _AIM_DLOGDP_SIZED)
    if under_range:
        widths[0] = _AIM_DLOGDP_UNDER_RANGE
    return block * widths


def _aps_header(file, delimiter, encoding) -> dict:
    """Parse the 6-line APS AIM header (sample time, density, channel bounds)."""
    meta = {}
    with open(file, "r", encoding=encoding, errors="replace") as f:
        for _ in range(6):
            key, _sep, value = f.readline().rstrip("\n").partition(delimiter)
            meta[key.strip()] = value.strip()
    return meta


def _aps_bins_nm(headers, lower_um, upper_um):
    """Aerodynamic bin midpoints and edges (nm) from the AIM column headers.

    ``headers`` are the 52 size-column labels: a "<x" catch-all followed by 51
    numeric midpoints in µm. Edges are arithmetic midpoints between bin centres,
    closed with the instrument's lower/upper channel bounds.

    Returns:
        tuple: ``(mids_nm, edges_nm, under_range)`` where ``under_range`` is
        True when the first column is the ``"<x"`` catch-all -- everything the
        instrument saw below its lower channel bound, lumped into one bin. It is
        a real measurement (and belongs in the total), but it is not a sized
        bin: its width is set by the detection limit rather than by the sizing,
        so it routinely holds a large share of all counts and swamps any
        size-resolved view. Flagged here so the plots can leave it out.
    """
    under_range = str(headers[0]).strip().startswith("<")
    mids_um = np.array(headers[1:], dtype=float)  # 51 numeric midpoints
    lowest = (mids_um[0] - lower_um) / 2.0 + lower_um  # centre of the catch-all
    mids_um = np.append(lowest, mids_um)
    inner = (mids_um[1:] - mids_um[:-1]) / 2.0 + mids_um[:-1]
    edges_um = np.concatenate([[lower_um], inner, [upper_um]])
    mids_nm = np.round(mids_um * 1000.0, 1)
    edges_nm = np.round(edges_um * 1000.0, 1)
    if under_range:
        # Override the catch-all's geometry with TSI's, *after* the edges are
        # built: edges come from the midpoints between successive mids, so
        # feeding 300 nm in would drag the next edge down with it and wreck
        # bin 1 as well. Only this bin's own two numbers change.
        mids_nm[0] = _UNDER_RANGE_MID_NM
        edges_nm[0] = _UNDER_RANGE_EDGE_NM
    return mids_nm, edges_nm, under_range


def load_aps_file(
    file: str, dtype: str | None = None, time_scale: float | None = None
) -> Aerosol2D:
    """Load a TSI APS 3321 AIM text export and return the size distribution.

        The APS sizes each particle both **aerodynamically** (time of flight)
        and, in *correlated* mode, **optically** (side scatter). This loader
        returns an :class:`~aerosoltools.aerosol3d.Aerosol3d` carrying both axes
        when the file is correlated, and a plain
        :class:`~aerosoltools.aerosol2d.Aerosol2D` (aerodynamic) when the APS was
        run in aerodynamic-only mode. The delimiter (comma or tab — an export
        choice) is sniffed automatically.

    Args:
        file (str): Path to the APS ``.txt`` export.
        dtype (str, optional): The weighting the file was exported with —
            ``"dN"`` (default), ``"dS"``, ``"dV"`` or ``"dM"``, each optionally
            with a ``"/dlogDp"`` suffix. The export is converted to number
            concentration from there, as every other loader does. Needed because
            the header does not reliably say: AIM writes the weighting of the
            *previously* saved file, so the first file of a saving session
            carries none at all (JesBL, GitHub #1). **Leave it unset only if the
            data really is plain dN** — nothing in the file can be checked
            against it.
        time_scale (float, optional): Stretch the time base by this factor about
            the first sample. A *correlated* measurement takes roughly
            :data:`APS_CORRELATED_TIME_SCALE` (1.095) × the nominal sample time
            and the instrument does not account for it, so its timestamps run
            progressively early. Left unset, a correlated file is corrected by
            that factor and an aerodynamic-only one is not.

            An aerodynamic-only *export* of a correlated *collection* is
            indistinguishable from an ordinary one — nothing in the header says
            which it was — so pass :data:`APS_CORRELATED_TIME_SCALE` explicitly
            for those. ``time_scale=1.0`` turns the correction off.

    Returns:
        Aerosol2D | Aerosol3d: The aerodynamic distribution (dN, cm⁻³). A
        correlated file additionally carries the optical distribution
        (``.optical``) and the optical×aerodynamic matrix (``.correlation``),
        for :meth:`~aerosoltools.aerosol3d.Aerosol3d.plot_aero_vs_optical`.

    Raises:
        ValueError: If the file does not look like an APS AIM export.

    Notes:
        Units: exports weighted as "Raw Counts" are converted to number
        concentration with the APS 1 L/min aerosol flow and the header's sample
        time (verified against the instrument's reported Total Conc.);
        concentration-weighted (correlated) exports are used as-is.

        Normalization: a ``/dlogDp`` export is undone with **AIM's own** channel
        widths (a flat 1/32 for the sized bins, 1/4 for the "<x" catch-all), not
        with the widths derived from the column headers — they differ, and the
        catch-all's differ a lot, because AIM treats it as starting at 300 nm.

        Optical axis: per the APS 3321 manual the optical "channels" are equal
        bins of the raw side-scatter *intensity* (their count set by the SCR
        command — 16 in these files), and the instrument calibrates only the
        aerodynamic axis (SCA), not scatter→size. The optical channels are
        therefore given a nominal log-spaced diameter over the manual's
        0.5–20 µm light-scattering range (``optical_nominal`` flag; the raw
        1–N channel indices are kept in ``optical_channel_index``).

    Examples:
        .. code-block:: python

            import aerosoltools as at

            aps = at.load_aps_file("KOBOT correlated AIM1.txt")
            aps.plot_psd()                 # aerodynamic PSD (inherited 2D API)
            if aps.is_correlated:
                aps.plot_aero_vs_optical()  # optical vs aerodynamic comparison
    """
    base_dtype, normalized = _resolve_dtype(dtype)
    encoding, delimiter = sniff(file)
    meta = _aps_header(file, delimiter, encoding)
    try:
        sample_time = float(meta.get("Sample Time", 1.0))
        lower_um = float(meta["Lower Channel Bound"])
        upper_um = float(meta["Upper Channel Bound"])
    except (KeyError, ValueError) as exc:
        raise FileFormatError("File does not look like an APS AIM export.") from exc

    df = read_table(file, delimiter=delimiter, encoding=encoding, header=6)
    if df.shape[1] < 56:
        raise FileFormatError("APS export has fewer size columns than expected.")

    headers = [str(c) for c in df.columns[_AERO_SLICE]]
    bin_mids, bin_edges, under_range = _aps_bins_nm(headers, lower_um, upper_um)

    weight = str(df.columns[3]).strip().lower()
    is_correlated = "correlat" in weight
    aero_block = df.iloc[:, _AERO_SLICE].apply(pd.to_numeric, errors="coerce")

    # Counts -> concentration for "Raw Counts" exports; correlated exports are
    # already in concentration.
    col3_vals = df.iloc[:, 3].astype(str).str.lower()
    raw_counts = col3_vals.str.contains("raw").any()
    if raw_counts:
        volume_cm3 = _APS_SAMPLE_FLOW_CM3_MIN * sample_time / 60.0
        aero_block = aero_block / volume_cm3

    if normalized:
        # Before anything sums over bins: the optical axis and the correlation
        # matrix sum across aerodynamic bins, which is meaningless while each
        # one is still divided by its own width.
        aero_block = _undo_aim_dlogdp(aero_block, under_range)

    dt = pd.to_datetime(
        df["Date"].ffill().astype(str) + " " + df["Start Time"].ffill().astype(str),
        format="%m/%d/%y %H:%M:%S",
        errors="coerce",
    )
    scale = APS_CORRELATED_TIME_SCALE if time_scale is None else float(time_scale)
    if scale != 1.0 and (time_scale is not None or is_correlated) and dt.notna().any():
        t0 = dt[dt.notna()].iloc[0]
        dt = t0 + (dt - t0) * scale
        meta["time_scale"] = scale

    if not is_correlated:
        aero_block.columns = [str(m) for m in bin_mids]
        aero_block.insert(0, "Total_conc", aero_block.sum(axis=1))
        aero_block.insert(0, "Datetime", dt.to_numpy())
        aero_block = aero_block.dropna(subset=["Datetime"])
        return _build_aero_2d(
            aero_block,
            bin_mids,
            bin_edges,
            meta,
            Aerosol2D,
            under_range,
            dtype=base_dtype,
        )

    # -- correlated: 16 optical channels per sample -> reshape ---------------
    n_opt = int(pd.to_numeric(df.iloc[:, 3], errors="coerce").max())
    n_rows = (len(df) // n_opt) * n_opt
    aero_arr = aero_block.to_numpy()[:n_rows].reshape(-1, n_opt, aero_block.shape[1])
    times = dt.to_numpy()[:n_rows][::n_opt]

    aero_time_bin = aero_arr.sum(axis=1)  # (n_samples, n_aero): sum over optical
    opt_time_chan = aero_arr.sum(axis=2)  # (n_samples, n_optical): sum over aero

    opt_mids, opt_edges = _optical_bins_nm(n_opt)

    aero_df = pd.DataFrame(aero_time_bin, columns=[str(m) for m in bin_mids])
    aero_df.insert(0, "Total_conc", aero_df.sum(axis=1))
    aero_df.insert(0, "Datetime", times)
    aero_df = aero_df.dropna(subset=["Datetime"])

    opt_df = pd.DataFrame(opt_time_chan, columns=[str(m) for m in opt_mids])
    opt_df.insert(0, "Total_conc", opt_df.sum(axis=1))
    opt_df.insert(0, "Datetime", times)
    opt_df = opt_df.dropna(subset=["Datetime"])
    optical = _build_aero_2d(
        opt_df, opt_mids, opt_edges, meta, Aerosol2D, dtype=base_dtype
    )
    optical._meta["instrument"] = "APS (optical)"
    optical._meta["optical_nominal"] = True
    optical._meta["optical_channel_index"] = list(range(1, n_opt + 1))

    # Correlation matrix: time × (optical_mid, aero_mid).
    cols = pd.MultiIndex.from_product([opt_mids, bin_mids], names=["optical", "aero"])
    corr = pd.DataFrame(
        aero_arr.reshape(aero_arr.shape[0], -1),
        index=pd.DatetimeIndex(times),
        columns=cols,
    ).dropna(how="all")

    aps = _build_aero_2d(
        aero_df, bin_mids, bin_edges, meta, Aerosol3d, under_range, dtype=base_dtype
    )
    aps._optical = optical
    aps._correlation = corr
    return aps


def _optical_bins_nm(n_opt):
    """Nominal log-spaced optical bin midpoints/edges over the scattering range.

    The APS reports only side-scatter *channel indices* (their number set by the
    SCR command), not diameters, so these are a nominal mapping over the
    manual's 0.5–20 µm light-scattering range — see ``_APS_OPTICAL_RANGE_NM``.
    """
    lo, hi = _APS_OPTICAL_RANGE_NM
    edges = np.round(np.geomspace(lo, hi, n_opt + 1), 1)
    mids = np.round(np.sqrt(edges[1:] * edges[:-1]), 1)
    return mids, edges


def _build_aero_2d(
    frame, bin_mids, bin_edges, meta, cls, under_range=False, dtype="dN"
):
    """Construct an Aerosol2D/3d from a prepared (Datetime, Total_conc, bins) df.

    Any ``/dlogDp`` weighting has already been undone by the caller (with AIM's
    widths), so the frame is unnormalized; it is converted to number
    concentration here when the export was not already number-weighted. The APS
    reports aerodynamic diameter (time-of-flight),
    which is density-independent — so, unlike the ELPI, changing density does NOT
    rescale the size axis; it only affects mass conversion. The AIM text export
    carries no instrument serial number (only the sample-file path), so the
    serial is left blank and the sample name kept as its own metadata field;
    the "Stokes Correction" export flag is kept for transparency.
    """
    sample_file = str(meta.get("Sample File", "")).replace("/", "\\").split("\\")[-1]
    return build_2d(
        frame.copy(),
        cls=cls,
        bin_edges=np.asarray(bin_edges, dtype=float),
        bin_mids=np.asarray(bin_mids, dtype=float),
        instrument="APS",
        serial_number="",
        unit=_DTYPE_UNITS[dtype],
        dtype=dtype,
        density=float(meta.get("Density", 1.0) or 1.0),
        extra_meta={
            "sample_file": sample_file,
            "stokes_correction": str(meta.get("Stokes Correction", "")).strip(),
            "sample_time_s": float(meta.get("Sample Time", 0) or 0),
            # The time-base stretch actually applied, or None when the file was
            # left on its own clock.
            "time_scale": meta.get("time_scale"),
            # Index of the leading under-range ("<x") catch-all bin, or None.
            "under_range_bin": 0 if under_range else None,
            # Nothing in the file states the weighting reliably, so record
            # whether it was told to us or merely assumed (GitHub #1).
            "dtype_source": "caller" if dtype != "dN" else "assumed dN",
        },
        to_number=dtype != "dN",
        unnormalize=False,
    )
