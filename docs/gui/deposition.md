# Deposition

How much of the measured aerosol actually deposits in the respiratory tract, and
where, at every point in time. [PM bands](pm-bands.md) splits the aerosol by
size; this tab splits it by **where it ends up**.

```{figure} ../_static/gui/tab-deposition.png
:alt: The Deposition tab with one curve per respiratory-tract region over time, plus the ambient concentration
:width: 100%

One curve per region over time, with the total dashed and the measured ambient
concentration dotted above them.
```

**Available for:** size-resolved (2D) datasets only — the deposited amount is
computed per size bin, so a single-channel instrument has no tab.

## Why the fractions are not the concentration

A particle has to be drawn in, and then survive the journey, to deposit. Both
depend strongly on size: the coarsest particles are filtered out in the nose and
throat, the finest reach the alveoli. So a record whose concentration is
dominated by coarse dust can deposit far less in the deep lung than one with the
same concentration of fine particles.

The model is **ICRP Publication 66**, the Human Respiratory Tract Model, as the
analytical parameterisation for a reference adult worker at light exercise,
breathing through the nose. It is the same model the rest of the library uses —
see {meth}`~aerosoltools.Aerosol2D.deposition_calc`.

## Regions

One checkbox per region; tick as many as you want to see.

| Region | What it covers |
| --- | --- |
| **Head airways** | Nose, mouth, pharynx, larynx — where the coarsest particles stop |
| **Tracheobronchial** | Trachea and the bronchial airways |
| **Alveolar** | The gas-exchange region, where the finest particles reach |
| **Total** | The whole respiratory tract |

**Total** is drawn dashed and grey rather than given a fourth colour, because it
is not a fourth region alongside the others. ICRP 66 parameterises it
separately, so it agrees with the sum of the other three only to within the
~3 % accuracy of the fits themselves.

## Basis

The quantity being deposited: number (`dN`, the default), mass (`dM`), surface
area (`dS`) or volume (`dV`).

This changes the picture a lot. Number is dominated by the finest particles, so
the alveolar curve is relatively large; mass is dominated by the coarsest, so
the head airways dominate. Mass, surface and volume all depend on the particle
density set on the [Metadata](metadata.md) tab.

## Inhalable

**On** (default) — the curves are the fraction of what was in the **ambient
air**, including ICRP 66's inhalability: particles too coarse to be drawn in at
all are already excluded. This is what you want when comparing against a
measured concentration.

**Off** — the fractions are of what is **inhaled** rather than what is in the
air. The coarse end then looks much larger, because the particles that never
entered are no longer counted against it.

## Show ambient

Draws the measured concentration as a dotted grey line, so the deposited amount
can be read as a share of what was in the air. The deposited curves can never
exceed it.

## Activity

Restricts the plot to one marked activity; leave it on **All data** for the
whole record. The legend reports each region's mean over whatever is shown, so
switching activity gives you the per-task means directly.

## Means in the legend

Each region's label — and the ambient line's, when shown — carries its mean.
The means are **time-weighted** and **follow the zoom**: zoom or pan and they are
recomputed for the window on screen, which the legend title then names (e.g.
*Means for 08:45–09:35*). They are weighted the same way as on the
[PM bands](pm-bands.md#means-in-the-legend) tab.

## Under the hood

```python
import aerosoltools as at

data = at.load_ops_file("measurement.csv")

# One deposited-concentration column per region, in extra_data
data.deposition_calc("alveolar", dtype="dN")     # -> "DEPN_alveolar"
data.deposition_calc("total", dtype="dN")        # -> "DEPN_total"

# The size-dependent fractions themselves
data.deposition_fraction("alveolar")             # per bin, indexed by bin mid
data.plot_deposition()                           # the four curves over size

# An inhaled dose over an activity, at a breathing rate (default 1.2 m³/h)
data.deposited_dose("alveolar", period="Sanding")
```

See {meth}`~aerosoltools.Aerosol2D.deposition_calc`,
{meth}`~aerosoltools.Aerosol2D.deposited_dose` and
{func}`~aerosoltools.icrp_deposition_fraction` in the API reference.
