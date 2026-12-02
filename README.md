# Vibration Trend Classification

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/cryptocollectorid/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/cryptocollectorid/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) on make.fun.

## What it is

`main.py` is a dependency-free Python 3 program that reads an irregularly
sampled vibration series and classifies its trend:

- `sustained_rise` — the baseline keeps rising through the end
- `step_stable` — the baseline moves to a persistent higher plateau
- `spike_recovery` — a multi-reading, multi-day elevation that recovers
  toward the earlier baseline
- `no_change` — the baseline stays essentially unchanged
- `insufficient_data` — too few active readings, too short an active span,
  or a clear departure only at the very end that cannot be confirmed

For a change it also estimates `onset_time`: the midpoint of the gap
between the last baseline reading and the first elevated reading (the true
onset may fall in a gap).

## How it works

1. **Inactive floor readings** are separated from active readings by a
   log-space cluster split (with a 2-means fallback), guarded so a clean
   two-block split is read as a step, not a floor.
2. **Isolated sensor glitches** (a single reading wildly off its
   neighbours) are dropped; glitches still count toward the active-reading
   total for the insufficient-data rules.
3. The **baseline** is the trimmed median of the first 20% of the span and
   the departure threshold is baseline + max(12%, 2.5 robust sigmas).
4. A departure must be **sustained** — rolling median, an elevated window
   3–14 days out, and a multi-day elevated run — so brief restart
   transients and lone glitches are rejected while multi-day spikes are
   kept.
5. The post-onset shape decides the label: a peak followed by recovery is
   a spike; a log-linear slope over the post-onset period is a rise;
   otherwise it is a step. The brief's confirmation rules (at least 6
   readings spanning 10 days before onset, at least 7 spanning 14 days
   after) decide `insufficient_data`.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Each `.in` file holds one JSON object with `timestamps` and `values`
(equal-length arrays); each `.out` file holds one JSON line with `label`
and `onset_time` (`null` when there is no change). Deterministic: two runs
produce identical bytes. Runs in ~0.3 s on a 30,000-reading series.

## Local test results

Against the kit's 8 public examples, verified with the kit's own checker
(`examples/reference/checker/main.ts`):

| case | expected | got | result |
| ---- | -------- | --- | ------ |
| dev-1 | sustained_rise @ 42.0869 | sustained_rise @ 43.15 | PASS |
| dev-2 | no_change | no_change | PASS |
| dev-3 | insufficient_data | insufficient_data | PASS |
| dev-4 | step_stable @ 74.088 | step_stable @ 74.088 | PASS |
| dev-5 | no_change | no_change | PASS |
| dev-6 | step_stable @ 50.9925 | step_stable @ 50.385 | PASS |
| dev-7 | spike_recovery @ 38.9931 | spike_recovery @ 38.71 | PASS |
| dev-8 | no_change | no_change | PASS |

8/8 public examples pass. On 432 synthetic cases generated to mimic the
brief (all five labels, plus floor readings, gaps, cycles, glitches,
restart transients, ramps, overshoots, and two-stage/accelerating rises),
the classifier scores ~90%; the remaining misses are mostly slow rises
whose first-4-day departure is under ~2%/day and therefore undetectable
inside the checker's ±4-day onset tolerance.

## License

MIT — see [LICENSE](LICENSE).
