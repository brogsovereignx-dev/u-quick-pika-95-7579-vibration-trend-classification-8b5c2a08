# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
($20, winner-takes-all).

## What it does

`main.py` (Python 3.13 standard library only) reads one UTF-8 JSON line
from a `.in` file and writes one JSON line to the matching `.out` file.
Input: `{"timestamps": [...], "values": [...]}` — elapsed days in
[0, 3650] and positive vibration amplitudes. Output:
`{"label": ..., "onset_time": ...}` where the label is one of
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`, and `onset_time` is the estimated change onset in
days (or `null`).

## Method

All analysis is done in log10 space, because the level changes are
multiplicative and the dynamic range is huge (inactive floor readings
sit near 0.03 while active levels reach ~80).

1. **Inactive floor removal.** Log-values are clustered on gaps
   > 0.15 dex. A cluster is floor when its median is under 0.12x the
   median of the largest cluster, or when it is a lower level that is
   repeatedly re-entered from a higher level (on/off cycling). A
   pre-change level that merely precedes a higher level (a step) is
   never removed by this rule.
2. **Glitch removal.** An isolated reading deviating > 0.5 dex from
   both neighbours (which agree within 0.3 dex) is dropped for shape
   analysis but kept for the rule A/B counts and spans.
3. **Baseline and noise.** The largest cluster inside the early
   window (first 20% of readings, capped to 30% of the time span)
   gives the baseline; the noise scale comes from successive
   differences inside that cluster and the MAD, floored at 0.02 dex
   and capped at 0.12 dex.
4. **Departure scan.** A rolling 5-median must exceed
   baseline + max(0.06, 2.5σ), with at least 3 of the next 7 readings
   elevated, so a single glitch cannot fire it while a short spike
   (3–4 readings) still can. After a long gap or at the very start
   the elevation must persist a few readings later (restart
   transients are rejected). If a departure turns out to be a
   temporary level, the scan re-runs after it and looks for a later
   real change.
5. **Rule C / insufficient data.** A departure of only 2–5 elevated
   readings at the very end, within 7 days of its midpoint and not
   decayed back to baseline, is `insufficient_data`. The same check
   runs on the trailing readings when no departure is found at all.
   Rules A (< 15 active readings) and B (active span < 14 days) are
   applied up front.
6. **Spike vs step vs rise.** If the tail recovers to baseline and
   the departure run is a genuine bump (peak above baseline +
   max(0.10, 2σ), ≥ 3 elevated readings spanning ≥ 2 days, ≥ 3
   recovery readings, not recurring at the same peak elsewhere and
   not longer than 21 days), it is `spike_recovery` with the onset at
   the midpoint between the last pre-elevation and first elevated
   reading. Otherwise an L1 model comparison decides between a
   two-constant step and a broken-line rise (free pre-slope, so
   baseline drift does not drag the kink early); a rise that stops
   rising and sits flat is reclassified as a step. Rise onsets are
   back-extrapolated from a line fitted to the early part of the
   risen segment in whichever of value/log space fits better.

## Running it

```sh
MAKEFUN_INPUT_DIR=/path/to/inputs MAKEFUN_OUTPUT_DIR=/path/to/outputs python3 main.py
```

Defaults are `/input` and `/output`. Deterministic: two runs write
identical bytes. A 30,000-reading case runs in ~0.35 s (limit 1.2 s).

## Validation

- All 8 public dev examples pass (label correct and onset within 4
  days of the reference bracket).
- 111/120 synthetic cases pass (40/40 on the first batch, 71/80 on a
  second held-out batch). The remaining failures are mostly rise-onset
  estimates on two-stage / decelerating rises and one cycle-block
  spike false positive.
