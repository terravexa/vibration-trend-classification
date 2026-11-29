# Vibration Trend Classification and Onset Estimation

Classifies a vibration-amplitude time series and estimates when its
baseline first departs, if it does.

## What it does

`main.py` (Python 3 standard library only) reads each `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) — one JSON line with
`timestamps` (elapsed days) and `values` (amplitudes) — and writes a
matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`) with
`label` and `onset_time`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data`. Onset is `null` unless the label is
a change.

The classifier works in log space, where level changes are
multiplicative. It separates low inactive/floor readings from active
ones by clustering log values, drops isolated sensor glitches with a
tight-neighbour median test, applies the insufficient-data rules
(fewer than 15 active readings, or an active span under 14 days, or a
clear departure confined to the last few readings), then scans for the
first sustained upward departure and classifies its post-onset shape:
a peak that recovers toward baseline is a spike, a level that keeps
climbing is a sustained rise, a persistent new plateau is a step.
Brief elevations that decay within a couple of days are treated as
restart transients, not changes.

## How to run

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=out python3 main.py
```

No third-party packages, no network access, deterministic.
