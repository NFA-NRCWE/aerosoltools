# Decay / Source

Fits an emission-and-decay model to concentration peaks, to answer questions like
*how strong was the source?* and *how fast did the room clear?* You mark a window
containing a rise, a peak and a decay, and the tab fits a single-zone model to it.

```{figure} ../_static/gui/tab-decay.png
:alt: The Decay tab showing a fitted emission and decay curve over a sharp concentration peak, with the fitted-parameter table below
:width: 100%

One fit over a sharp release: the model curve in red over the measured points,
with every fitted parameter in the table below.
```

**Available for:** every dataset.

## Fitting a decay

1. Click **Mark new fitting area**.
2. Drag across the plot over a window that spans the **rise, the peak and the
   decay**. Including the flat background before the rise helps.

The window becomes a persistent fit: a shaded region plus its fitted curve, with
its parameters loaded into the fields above the plot and a row added to the
table. You can mark **several** decays on one plot — each is fitted separately
and saved with the project.

## Metric and model

**Metric** chooses what is fitted — number concentration by default, or any other
quantity the instrument provides.

**Model** chooses the loss kinetics:

| Model | Losses behave as | Typically |
| --- | --- | --- |
| **Zeroth order** | constant, independent of concentration | a fixed extraction rate |
| **First order** | proportional to concentration | air exchange and deposition |
| **Second order** | proportional to concentration² | coagulation |
| **Combined** | first + second order together | both at once |
| **Auto (best fit)** | all of the above, best one chosen | when you are not sure |

**Auto** favours the simpler model when the fit quality is comparable, which
avoids reading physics into a marginal improvement.

## Turning a rate into a source strength

**Volume (m³)** — the chamber or room volume. Given it, the fitted emission rate
becomes a **source strength** (emission rate × volume) and a **total emitted
amount**, which is usually the number you actually want.

**ACH (1/h)** — an independently known air exchange rate. Given it, the
wall-loss/deposition rate is reported as the fitted first-order loss *minus* this
value, separating removal by ventilation from removal onto surfaces.

Both are optional; leave them blank to get the raw fitted rates.

## Adjusting a fit by hand

An automatic fit is a starting point. **Adjust** turns the mouse into a fit
editor:

- Click **inside** a region to select that fit — its handles appear and its
  parameters load into the fields.
- Drag the handles, or **scroll over the plot**, to change the decay rate.
- Click outside the region, or press **Esc**, to deselect.
- Toggle **Adjust** off to go back to zooming and panning.

The fields above the plot can also be typed into directly:

| Field | Meaning |
| --- | --- |
| **P₀** | Background concentration — a starting guess, unless **Lock** is ticked (below). |
| **Peak** | Concentration at source-off — a starting guess. |
| **Rate (1/h)** | First-order-equivalent loss rate. |
| **Emission start** | When the source started — `HH:MM:SS` (taken on the region's date) or a full date and time, or drag the green line. |
| **Source-off** | When the source stopped, at the peak — or drag the red line. |

Then:

- **Fit** optimises the fit starting from your values. The background, start
  level and peak you set are starting guesses the fit refines; the timing is
  taken as given, and so is P₀ while it is locked.
- Without pressing **Fit**, values you typed or dragged are used **as-is**; the
  **Mode** column says which of the two you are looking at.
- **Reset guess** discards your manual values and re-fits automatically (in a
  size bin's view, just that bin's).
- **Delete fit** removes the selected fit and its region.

### Locking the background

A peak in a busy stretch — one event after another — never decays back to the
true background, so the fit tends to put P₀ just under the lowest point of the
tail. When you know the background better than the window does, tick **Lock**
next to P₀. The locked level is held while everything else (decay rate, peak,
start level) is fitted around it, and its line is drawn solid. Two sources:

- **at this value** — the value in the P₀ field, typed or dragged. Dragging the
  line moves the lock and re-fits. It applies to the fit being adjusted: the
  total, or the size bin picked (below).
- **from activity: …** — the time-weighted mean over an activity, for example a
  quiet period marked **Background** on the [Time series](time-series.md) tab.
  The total *and every size bin* take their own mean over that period, so the
  per-bin backgrounds add up to the total's. The background has to be the same
  then as during the event, so mark a period close to it.

```{note}
The fitted curve starts at the first sample inside the region and bends exactly
at the green (emission start) and red (source-off) lines, whatever the sampling
interval.
```

The **region's own edges are draggable too** — the two blue vertical lines at its
ends. They matter more than they look: where the region *starts* decides how much
pre-emission data the initial excess is fitted over, and where it *ends* decides
how much of the tail the background is measured from. Moving either re-fits.

```{note}
The start level can never sit **below** the background: an excess is an excess.
Where the data would rather have it lower, the fit is pinned at the background
and the **Mode** column says *start at bound*, with the status line naming the
usual cause — a region that ends while the trace is still falling, which places
the background above the true one. Extend the region end and re-fit.
```

```{tip}
If a fit looks wrong, the timing is the usual culprit. Drag the green
(emission start) and red (source-off) lines onto the real rise and peak, then
press **Fit** again.
```

## Per size bin

**Per size bin** repeats the fit for every size bin over the same window, adding
a row per bin to the table. This shows whether small and large particles decayed
at the same rate — they often do not, since deposition is size-dependent. Bins
fitting poorly (R² < 0.5) are flagged and excluded.

Each bin is fitted on **the same metric as the total**: with *Mass
concentration* chosen, every bin is that bin's mass; with a PM fraction, the bin
weighted by the same size-selection curve. The bins therefore add up to the
total being fitted. Picking a bin (below) rescales the y-axis to that bin, keeping
the time zoom; picking **Total** rescales it back.

**Emission start and source-off are inherited from the total fit** and held
fixed: one emission event starts and stops once, whatever size it produced, and
letting each bin find its own timing just lets noise on a small bin move it.
Override them on the total if a particular record needs it.

**Adjusting one bin.** The picker beside the checkbox chooses which fit the
handles and fields act on. Leave it on **Total** for the total-concentration
fit, or pick a bin to see *that bin's* trace with its own fit and handles on top
and adjust it as you would the total. A bin you adjust keeps your values; the
others go on being fitted. In a bin's view the green and red timing lines are
drawn faintly and cannot be moved — the timing is set on **Total**. Only the
timing and the decay rate carry over from the total to the bins; its background,
start level and peak are totals, far too large for a single bin.

**The plotted curve becomes the sum of the per-bin fits**, which is what the
per-bin numbers in the table actually add up to. The total-concentration fit
stays on the plot as a thin dotted line so you can compare the two.

**Log Y** log-scales the concentration axis, which usually makes an exponential
decay easier to judge by eye.

## The results table

One row per fit (plus one per size bin, if enabled), with the region and timing
(as full dates and times, so fits on different days stay apart),
the model used, the number of points, R² for the whole curve and for the decay
part alone, and the fitted background, peak, decay rate, emission rate,
first-order loss and half-life.

With per-bin fitting on, the bin rows are followed by a **sum** row for the
summed curve. It fills only what survives summing — the levels, the peak, the
emission rate, the source strength, the total emitted, and R² and decay R²
recomputed against the measured total. Every loss-rate column is left **blank**,
and deliberately so: the sum of exponentials with different rate constants is
not itself an exponential, so no single rate, half-life or wall loss describes
it. Quote the total-concentration fit's rate, or the per-bin rates.

**Export table…** writes it to Excel or CSV; **Save plot…** exports the figure.

## Under the hood

```python
import aerosoltools as at

data = at.load_ns_file("measurement.csv")
result = data.fit_decay(
    period=("2023-09-11 14:45", "2023-09-11 15:55"),
    metric="PNC",
    model="auto",     # the Model drop-down
    volume=20.0,      # Volume (m³)
)
```

See [9 — Decay and source fitting](../examples/09-decay-and-source.ipynb).
