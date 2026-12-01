"""
Tools for loading and analyzing aerosol instrument data.

This package provides core data structures and loader functions for
post-processing data from a variety of aerosol instruments. It is
intended for workflows involving time-resolved, size-resolved, and
instrument-specific particle measurements.

Naming convention
-----------------
Public functions use PEP 8 ``snake_case`` names (e.g. ``load_elpi_file``,
``plot_correlation``). Classes use ``PascalCase`` (e.g. ``Aerosol2D``,
``DiSCmini``). The legacy ``PascalCase`` function spellings (``Load_ELPI_file``,
``Plot_correlation``, …) have been removed.

Classes
-------
Particle instruments (expose ``total_concentration``):

Aerosol1D
    Time-resolved scalar aerosol data (e.g., total particle concentration).
Aerosol2D
    Time- and size-resolved aerosol data (e.g., particle size distributions).
Aerosol3d
    Dual-distribution size-resolved data (e.g., APS aerodynamic + optical).
DiSCmini
    DiSCmini number/size/LDSA dosimeter; see ``.size`` / ``.ldsa``.
DustTrak
    DustTrak PM mass fractions; see ``.pm1`` / ``.pm2_5`` / … / ``.total``.
ELPI
    Electrical low-pressure impactor (density-dependent size axis).
Ranger
    Ranger PM mass fractions (PM1 / PM2.5 / PMrsp / PM10 / TSP).

Non-particle instruments (no ``total_concentration``; use their domain
accessors and ``.dtype`` / ``.unit`` metadata instead):

Gas1D
    Single-gas concentration (e.g., Ranger Cl₂/NO₂); see ``.concentration``.
Aethalometer
    Wavelength-resolved black-carbon mass; see ``.ir_bcc``/``.uv_bcc``/….
Environmental1D
    Environmental / weather channels; see ``.temperature``/``.rh``/….
Partector
    Lung-deposited surface area (LDSA) dosimeter; see ``.ldsa``.

The legacy ``AerosolAlt`` catch-all has been removed; instruments that used it
now have dedicated classes (above).

Loader functions
----------------
load_simple_acsm_file
    Load simple output from ACSM in five catagories (Aerodyne).
load_aethalometer_file
    Load black carbon mass data from MicroAeth / aethalometers.
load_aps_file
    Load 2d ord 3d data from APS (APS, TSI).
load_cpc_file
    Load data from condensation particle counters (CPC, TSI).
load_devlabs_file
    Load weather station data from DevLabs instrument.
load_discmini_file
    Load data from DiSCmini personal dosimeters (Testo).
load_dusttrak_file
    Load PM mass concentration data from DustTrak instruments.
load_elpi_file
    Load data from electrical low-pressure impactors (ELPI, Dekati).
load_fmps_file
    Load data from fast mobility particle sizers (FMPS, TSI).
load_fourtec_file
    Load environmental logger data (e.g., temperature / relative humidity).
load_grimm_file
    Load data from Grimm optical particle counters.
load_ns_file
    Load data from NanoScan SMPS (NS, TSI).
load_opcn3_file
    Load data from Alphasense OPC-N3 optical particle counters.
load_ops_file
    Load data from optical particle sizers (OPS, TSI).
load_partector_file
    Load data from Naneos Partector particle dosimeters.
load_smps_file
    Load data from scanning mobility particle sizers (SMPS, TSI).
load_tiger_file
    Load data from handheld VOC detector (VOC, ION).
load_data_from_folder
    Dispatch the appropriate loader over all files in a folder and
    return the combined dataset(s).
load_all
    Like :func:`load_file`, but always returns a list -- use it when the
    file may hold several measured components (e.g. a multi-head Ranger
    export) and the calling code must not care which.

Exposure & dose
---------------
icrp_deposition_fraction
    ICRP 66 regional lung-deposition fraction as a function of particle
    size (head airways / tracheobronchial / alveolar / total). The
    size-resolved classes expose it as ``deposition_fraction``,
    ``deposited_size_distribution``, ``deposition_calc``,
    ``deposited_dose`` and ``plot_deposition``.
inhalable_fraction
    ICRP 66 inhalability — the fraction of ambient particles drawn into
    the airways at all.
load_exposure_limits
    Danish occupational exposure limits for dust (Bilag 2, Afsnit B of the
    limit-value order), parsed from Retsinformation and tagged with the
    order's number and date. Fetching a newer order lives in
    :mod:`aerosoltools.exposure_limits`.

Intercomparison (multi-dataset) workflows
-----------------------------------------
combine_size_ranges
    Stitch two range-extending instruments (e.g. NanoScan + OPS) into a
    single size-resolved dataset with a chosen crossover diameter.
combine_measurements
    Concatenate several runs of the same instrument into one time series.
plot_correlation
    Plot and fit correlations between two aerosol time series (e.g.,
    instrument inter-comparisons).
bland_altman_analysis
    Bland-Altman (difference) agreement plot between two datasets.
calibrate_against_reference
    Fit and apply a calibration of one dataset against a reference, returning
    ``(calibrated, model)``.

Advanced multi-dataset workflows (``fit_calibration``, ``apply_calibration``,
``CalibrationModel``, …) live under :mod:`aerosoltools.intercomparison`.

Result types
------------
Typed records returned by the fitting/analysis methods (each stays
back-compatible with the plain container it replaced):

DecayResult
    Emission+decay fit from ``Aerosol1D.fit_decay`` — attribute access plus a
    read-only mapping view. Pair it with ``decay_curve`` to reconstruct the
    fitted curve for plotting.
PSDFitResult
    Lognormal PSD fit from ``Aerosol2D.fit_psd`` — a ``NamedTuple`` (tuple
    unpacking still works) with ``.modes`` / ``.errors`` / ``.evaluate(dp)``.
CorrelationCube
    Time × optical × aerodynamic cube from ``Aerosol3d.correlation_cube``.

Typical usage example
---------------------
    >>> import aerosoltools as at
    >>> ns = at.load_ns_file("nanoscan_example.txt")
    >>> ops = at.load_ops_file("ops_example.txt")
    >>> combined = at.combine_size_ranges(ns, ops, crossover=400)
"""

from ._core.decay import DecayResult, decay_curve
from ._core.deposition import (
    REGION_LABELS,
    icrp_deposition_fraction,
    inhalable_fraction,
)
from ._core.fitting import PSDFitResult, lognormal_modes
from .acsm_simple import ACSM_simple
from .aerosol1d import Aerosol1D
from .aerosol2d import Aerosol2D
from .aerosol3d import Aerosol3d, CorrelationCube
from .aethalometer import Aethalometer
from .discmini import DiSCmini
from .dusttrak import DustTrak
from .elpi import ELPI
from .environmental import Environmental1D
from .exposure_limits import ExposureLimit, ExposureLimitList, load_exposure_limits
from .gas1d import Gas1D
from .intercomparison import (
    bland_altman_analysis,
    calibrate_against_reference,
    combine_measurements,
    combine_size_ranges,
    fit_data,
    plot_correlation,
    wind_rose,
    wind_rose_inv,
)
from .loaders import (
    INSTRUMENT_LOADERS,
    LoaderError,
    detect_instrument,
    load_aethalometer_file,
    load_all,
    load_aps_file,
    load_cpc_file,
    load_data_from_folder,
    load_devlabs_file,
    load_discmini_file,
    load_discmini_raw_file,
    load_dusttrak_file,
    load_elpi_file,
    load_file,
    load_fmps_file,
    load_fourtec_file,
    load_grimm_file,
    load_ns_file,
    load_opcn3_file,
    load_ops_file,
    load_partector_file,
    load_ranger_file,
    load_simple_acsm_file,
    load_smps_file,
    load_tiger_file,
)
from .partector import Partector
from .ranger import Ranger

__all__ = [
    # Particle classes
    "Aerosol1D",
    "Aerosol2D",
    "Aerosol3d",
    "CorrelationCube",
    "DiSCmini",
    "DustTrak",
    "ELPI",
    "Ranger",
    # Non-particle classes
    "ACSM_simple",
    "Aethalometer",
    "Environmental1D",
    "Gas1D",
    "Partector",
    # Intercomparison (multi-dataset) workflows
    "bland_altman_analysis",
    "combine_size_ranges",
    "fit_data",
    "plot_correlation",
    "combine_measurements",
    "calibrate_against_reference",
    "wind_rose",
    "wind_rose_inv",
    # Size-distribution fitting
    "lognormal_modes",
    "PSDFitResult",
    # Decay fitting
    "DecayResult",
    "decay_curve",
    # Lung deposition (ICRP 66)
    "icrp_deposition_fraction",
    "inhalable_fraction",
    "REGION_LABELS",
    # Occupational exposure limits
    "load_exposure_limits",
    "ExposureLimit",
    "ExposureLimitList",
    # Loading: auto-detect entry point + registry + error base
    "load_file",
    "load_all",
    "detect_instrument",
    "INSTRUMENT_LOADERS",
    "LoaderError",
    # Per-instrument loaders
    "load_simple_acsm_file",
    "load_aethalometer_file",
    "load_aps_file",
    "load_cpc_file",
    "load_devlabs_file",
    "load_discmini_file",
    "load_discmini_raw_file",
    "load_dusttrak_file",
    "load_elpi_file",
    "load_fmps_file",
    "load_fourtec_file",
    "load_grimm_file",
    "load_ns_file",
    "load_opcn3_file",
    "load_ops_file",
    "load_partector_file",
    "load_ranger_file",
    "load_smps_file",
    "load_tiger_file",
    "load_data_from_folder",
]
