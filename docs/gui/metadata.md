# Metadata

What the program knows about the dataset, plus the instrument-specific settings
that belong to it: particle density, size-bin cropping, diffusion-loss
correction and calibration. If a number looks wrong elsewhere in the app, this
is usually where you fix it.

```{figure} ../_static/gui/tab-metadata.png
:alt: The Metadata tab showing the metadata table, the per-bin size table and the density and correction controls
:width: 100%

Metadata extracted from the file, the full size-bin table, and the controls
that belong to the dataset itself.
```

**Available for:** every dataset. The size-bin table and the size-related
controls appear only for size-resolved data.

## The metadata table

Read-only. Shows what the loader extracted from the raw file and what the
program has maintained since — instrument, serial number, units, sampling
settings and any loader-specific fields. Worth checking after loading an
unfamiliar file.

## The size-bin table

Every size bin's edges and midpoint diameter. When you apply a calibration or a
diffusion-loss correction, this table also shows each bin's calibration function
and transmission efficiency, so you can see exactly what was applied per bin.

## Measurement

The name of the measured quantity — `Cl₂`, `IR BCc`, and so on. It replaces the
generic "Total concentration" on the y-axis and in legends across every pane.
Clear the field to go back to the default label.

Mostly relevant for gas and black-carbon instruments, where "concentration" alone
is ambiguous.

## Particle density

The density (g/cm³) used for every mass-based conversion — `dM` in the plots and
exports, and the PM bands. The default comes from the file where the instrument
records it, otherwise from a sensible assumption; set it to the density of the
material you actually measured.

Tick **apply to all datasets** to push the same value to every dataset in the
project at once, which is normally what you want when several instruments
sampled the same aerosol. ELPI datasets are left out (below).

### ELPI

For an **ELPI**, density does more than scale mass: the impactor sorts particles
by how they move in air, so the particle *sizes* — and from them the particle
*numbers* — are calculated for one density. Hence:

- **A file exported by the Dekati software** keeps the density it was
  calculated at. The control shows it but cannot change it; re-export from the
  Dekati software at the density you need.
- **A raw file** (stage currents, converted to particle numbers in aerosoltools)
  can be recalculated for another density, after a confirmation: the sizes and
  numbers are then aerosoltools' calculation, not the Dekati software's. The
  density the file was calculated at is kept in the metadata
  (`density_original`). To use different densities for different periods,
  split the dataset with **Extract range** on the Time series tab first.
- **Bin edges** are the impactor's stage cut-offs converted to the density
  (the lowest at the 6 nm filter limit). At high density stage 2's cut-off can
  fall below 6 nm, leaving stage 1 without a valid size range: its edges are
  then kept in order, its midpoint is the Dekati software's, and a warning says
  so.

In scripts, changing an export's density still works but warns that it will be
refused in a future version.

## Show axis (APS)

Only for a correlated APS. Chooses which of its two size axes — **Aerodynamic**
or **Optical** — the other tabs show and analyse. Both behave as ordinary
size-resolved data. The [Aero ↔ Optical](aero-optical.md) tab shows the two
together.

## Crop size bins

Drops the bins outside the range you give, in nanometres. Useful when an
instrument's first or last bins are unreliable — a common case, and one worth
checking on the [PSD](psd.md) tab, where a bad edge bin distorts a fit.

This is a **structural** change: it alters the dataset. Use **Reload** in the
sidebar to undo it.

## Diffusion loss correction

Corrects for particles lost to the walls of the sampling tube, which matters most
for the smallest sizes and long or narrow tubing. Enter the **tube length** (m),
**inner diameter** (mm) and **flow** (L/min), then click **Apply diffusion
correction**: each size bin is divided by its transmission efficiency to recover
the concentration upstream of the tube. The per-bin efficiencies then appear in
the size table, and the tubing used is recorded in the metadata
(`diffusion_tubing`).

**No tubing?** Leave all three fields empty (or enter a length of 0) and click
the button: you are asked *"No tubing values were provided, mark the data as
corrected?"* — Yes leaves the data as measured, sets every efficiency to 1 and
marks the dataset as corrected.

Also structural — **Reload** undoes it.

## Calibration

Shows a calibration fitted for this instrument on the
[Correlation](correlation.md) tab.

- **Apply calibration** toggles it on and off. With it off, every pane shows the
  original, uncalibrated data.
- **Reset** removes the calibration entirely and restores the original data.

## Under the hood

```python
import aerosoltools as at

data = at.load_ops_file("measurement.csv")
data.set_density(2.5)                          # Particle density
data.correct_diffusion_losses(                 # Diffusion loss correction
    D_tube=0.004,   # inner diameter, m
    L=1.5,          # tube length, m
    Q=1.0,          # flow, L/min
)
data.apply_calibration(model)                  # Calibration
```

See
[6 — Dtypes, density and corrections](../examples/06-dtypes-density-corrections.ipynb)
for density and corrections, and
[10b — Calibration](../examples/10b-calibration.ipynb) for calibration models.
