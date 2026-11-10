# Time series

Concentration over time for the active dataset, and the place where you do three
things: mark **what happened when**, clean the data up, and cut it into pieces.
Most sessions start here.

```{figure} ../_static/gui/tab-timeseries.png
:alt: The Time series tab with the data adjustments panel, a concentration trace with three shaded activities, and the activities list
:width: 100%

Three marked activities shaded on the trace, the data-adjustment controls
above, and the activities list on the right.
```

**Available for:** every dataset.

## Choosing what to plot

**Series** picks the line. You always get **Total concentration**; size-resolved
instruments additionally offer mass, surface-area and volume concentration, and
any auxiliary channels the instrument logged appear below an **Extra** heading.

**Log Y** switches the y-axis to logarithmic — usually the right choice when a
peak is orders of magnitude above the background. **Y min** / **Y max** override
the automatic limits; leave them blank for auto.

**Show activities** shades the marked periods, each in its own colour with a
legend.

**Threshold** draws a horizontal reference line — an occupational exposure limit,
say. Enter the value and, optionally, a label for the legend such as `OEL`. Or
use the **OEL…** button next to it and pick a substance from the Danish
limit-value order (see [Summary](summary.md), *Substance*): its 8-hour limit
(dashed) and short-term limit (dotted) are drawn together, since both apply at
once — untick either in the same dialog. The lines follow the plotted unit
(0.1 mg/m³ is drawn at 100 on a µg/m³ axis) and disappear, with a note on the
plot, while a series that is not a mass concentration is shown. When the
series' size fraction does not fit the limit — PM1 against a respirable limit,
say — a warning is written on the plot, naming the variant of the substance
that would fit where there is one. Typing a value replaces the lines with a
plain threshold.

Scroll to zoom, right-drag to pan, and use the toolbar's home button to get back.

## Marking activities

This is the core workflow of the whole application.

1. Click **Mark activities** to arm it.
2. Drag across the plot over the period you want.
3. Name it — or pick an existing name from the list to add **another occurrence**
   of the same task.

The marked period appears shaded, and the task joins the **Activities** list on
the right. One task can have as many separate occurrences as you like; they are
all reported together.

**Several regions at once:** hold **Shift** and drag each region in turn. They
stay lightly shaded while you go; release **Shift** and you are asked for the
task's name once, for all of them. Regions that overlap or touch become one
period. **Esc** discards the regions still waiting for a name.

A new task applies to the **active dataset only**. That is deliberate — you often
mark on the instrument where the event is clearest. To share it:

- **Applies to…** — choose whether the selected task covers all datasets or a
  chosen subset. Because activities are stored in absolute time, every instrument
  that was running then picks up the same window.

The remaining buttons act on the task selected in the list:

- **Edit selected activity** — open its periods for editing. You can **Add
  period**, **Remove selected**, and adjust the start and end times by hand.
  Double-clicking a task in the list does the same thing.
- **Rename selected activity** — rename it everywhere it applies.
- **Delete selected activity** — remove it from the project.
- **Colour selected activity…** — pick the colour it is shaded with, everywhere
  it is plotted. Without a pick, each new task takes the next free colour from a
  shared palette, so adding a task never recolours the ones you already have.
  The list shows each task's colour as a swatch, and the pick is saved with the
  project.
- **Combine activities…** — build a new task out of two or more existing ones.
  Tick the ones to combine and choose:

  - **Union** — every period of any of them, with overlapping or touching
    periods merged into one.
  - **Intersection** — only the time *all* of them cover: "sanding **while**
    extraction was off". If they never overlap you still get the task, with no
    periods, so you can see that and delete it.

  The tasks you combine are kept, unless you tick **Delete the combined
  activities afterwards** — which saves removing a long list of them one by one.
- **Copy all periods** — puts every task's periods on the clipboard as
  *Activity / Start / End* columns, ready to paste into Excel or a report.

Each entry in the list is annotated with the datasets it applies to, so you can
see and manage scoped tasks from any dataset.

### Pasting a list of periods

When the periods already exist in a spreadsheet or a field log, you do not have
to mark them one by one. Copy two columns — start and end — and click **New
activity from a list…**: name the task (or pick an existing one to add to it),
and the periods on the clipboard are pasted into its period editor. Each row
becomes one period. Inside **Edit selected activity**, **Paste periods** does
the same for the task you opened.

- Tab-separated (as Excel copies), semicolon- or comma-separated text all work.
  Extra columns such as a name or a row number, and a header row, are ignored.
- Dates can be ISO (`2026-09-03 10:00`), day-first (`03-09-2026 10:00`,
  `03.09.2026 10.00`) or month-first (`09/03/2026 10:00 AM`). Where a date could
  be read either way, the reading that fits the data is used — day-first if both
  fit — and the dialog says which.
- Times without a date (`10:00`) are placed on the first day of the data; a
  period that ends after midnight rolls over to the next day.
- If the activity had no periods yet, the pasted ones replace the placeholder
  row; otherwise they are added. Check them in the table before pressing
  **OK**. Like a marked task, a new one applies to the active dataset only.

**Copy periods** in the same dialog does the reverse for one task: two columns
that paste into Excel, or into another task.

## Adjusting the data

The **Data adjustments** panel sits above the plot so that processing happens
where you can see its effect.

**Crop** — keep only the data between two timestamps. Type them, or click **Crop
to view** to crop to whatever you have currently zoomed to, which is usually
faster.

**Resample** — change the time step (`1min`, `30s`, …) with an aggregation of
`mean`, `median`, `min`, `max` or `sum`. Use it to bring instruments logging at
different rates onto a comparable footing, or to thin out a very long record.

**Smooth** — a rolling window over a number of samples, again with a choice of
aggregation. Useful for a noisy trace, but remember it flattens short peaks.

**Time shift** — move the whole record forwards or backwards. This is how you fix
an instrument whose clock was wrong. (To line datasets up *visually* without
changing them, use the shift column on the [Overlay](overlay.md) tab instead.)

```{tip}
**Reload** in the sidebar re-reads the source file, undoing resampling,
smoothing and time shifts. There is no undo stack, so Reload is your safety net.
```

## Cutting a dataset up

**Extract range** toggles extraction on; then drag a window on the plot. What
happens next depends on one checkbox:

- **Copy the window to a new dataset (keep the original)** ticked — the window is
  copied into a new dataset under the name you give, and the original is left
  alone. Good for pulling one interesting event out for closer study.
- Unticked — the dataset is **split** at the window edges: the data before the
  window, the window itself, and the data after it each become a separate
  dataset, and the original is removed. A window in the middle gives three
  datasets; one touching an end gives two.

Either way the new datasets inherit the activities that apply to them.

## Under the hood

```python
import aerosoltools as at

data = at.load_ops_file("measurement.csv")
data.mark_activities({"Sanding": [("2023-10-23 14:00", "2023-10-23 16:00")]})
data.timecrop("2023-10-23 13:30", "2023-10-26 22:50")
data.timerebin("1min")        # Resample
data.timesmooth(5)            # Smooth
data.timeshift(-30)           # Time shift
data.plot_timeseries()

# Colour selected activity… — the same override from a script
data.plot_total_conc(mark_activities=True, activity_colors={"Sanding": "#d62728"})
```

See [2 — Time adjustments](../examples/02-time-adjustments.ipynb),
[3 — Activities](../examples/03-activities.ipynb) and
[5 — Plotting](../examples/05-plotting.ipynb).
