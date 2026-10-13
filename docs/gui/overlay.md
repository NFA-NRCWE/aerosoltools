# Overlay

Several datasets on one time axis — and, if you want, several different
quantities at once, each on its own y-axis. This is how you check whether two
instruments saw the same event, and how you plot quantities whose magnitudes have
nothing in common.

The tab **starts empty**. You add one variable at a time, so a project with five
instruments does not open with every channel drawn at once.

```{figure} ../_static/gui/tab-overlay.png
:alt: The Overlay tab with number concentration on the left axis and mass concentration on the right, for three datasets
:width: 100%

Number concentration (left axis) and mass concentration (right axis) for three
datasets. Colour identifies the dataset, line style the metric.
```

**Available for:** any project; most useful with two or more datasets.

## Reading the plot

Two visual codes, used consistently:

- **Colour identifies the dataset** — the same colour it has in the sidebar and
  in every other plot. Change it with **Colour…** in the sidebar.
- **Line style separates one dataset's own variables** — solid, dashed, dash-dot,
  dotted, in the order you added them. Colour already says which dataset a curve
  belongs to, so the style only has to tell that dataset's series apart.

## Adding variables

**Add variable…** asks for a dataset, then one of *its* parameters:

- a particle size-distribution total — **Number**, **Mass**, **Surface area** or
  **Volume concentration**;
- a **named measurement**, such as a black-carbon or gas channel;
- an instrument channel, or one of its extras;
- an individual **size bin**, for a size-resolved dataset.

Each variable belongs to one dataset, so two instruments need not show the same
quantity, and one instrument can contribute several — its total concentration
and one of its bins, say.

## Axes

The y-axes are assigned by **unit**, not by the order you add things. A new
variable joins the first axis whose unit it matches; if none matches, it takes
the next free axis (1 = left, 2 = right, 3 = second right).

So an aethalometer's IR BCc lands on the same axis as mass-converted OPS data,
because both are µg/m³ — while a number concentration in cm⁻³ gets an axis of
its own. That is the whole point of the tab: on one axis the smaller quantity
flattens onto the baseline.

The **→** box on each variable overrides the choice when you want something
else. **Remove variable** takes the selected one off the plot, and if that
empties an axis the ones after it move up — remove the only series on axis 1 and
axis 2 becomes axis 1.

Each axis has its own **min**, **max** and **log** controls.

## The variable list

The right-hand panel lists each dataset with its time shift, and the variables
plotted from it underneath:

| | Dataset / variable | Shift / axis |
| --- | --- | --- |
| ☑ | **Aethalometer** | `0:00:00` |
| ☑ | IR BCc | →2 |
| ☑ | **OPS** | `0:00:00` |
| ☑ | 337.0 | →1 |
| ☑ | Mass concentration | →2 |

Unticking a variable hides it without removing it, so you can compare with and
without a series. Unticking a *dataset* hides everything from it at once. The
list is saved with the project.

## Normalize (0–1)

Scales every series to the 0–1 range and puts them all on one axis. Magnitudes
and units are discarded, leaving only the **shape** — which is exactly what you
want when asking "did these two instruments see the same event?" rather than "did
they agree on the value?"

## Lining datasets up in time

Instrument clocks drift. The **Shift** column beside each dataset applies a
**view-only** time shift as `h:mm:ss` — for example `-0:00:30` moves it 30 seconds
earlier. A bare number is read as seconds.

Click into the field and **scroll the mouse wheel** to nudge by ±1 s, or Ctrl +
scroll for ±1 min, watching the peaks line up as you go.

Nothing is modified while you do this. When the alignment is right, **Apply
shifts permanently** bakes the current shifts into the datasets' time axes.
Shared activities keep their absolute times, so your task marks stay where they
were.

```{tip}
To correct a clock properly — permanently, and before any analysis — use the
**Time shift** control on the [Time series](time-series.md) tab. The Overlay
shift is for finding the offset; the Time series one is for fixing it.
```

## Other controls

**Show activities** shades the project's activities across every dataset, so you
can see how different instruments behaved within the same task window.

**Threshold** draws a reference line with an optional legend label on the left
y-axis; its **OEL…** button draws a substance's 8-hour and short-term limits
instead, with the same unit and size-fraction checks as on
[Time series](time-series.md) (not shown in normalised view).

## Under the hood

```python
import aerosoltools as at

a = at.load_ops_file("ops.csv")
b = at.load_ns_file("nanoscan.csv")

b.timeshift(seconds=-30)     # Apply shifts permanently

fig, ax = a.plot_total_conc()
b.plot_total_conc(ax=ax)
```

See [5 — Plotting](../examples/05-plotting.ipynb) and
[7 — Combining datasets](../examples/07-combining-datasets.ipynb).
