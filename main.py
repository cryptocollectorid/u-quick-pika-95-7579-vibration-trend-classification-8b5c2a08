"""Vibration trend classifier.

Reads an irregularly sampled vibration series and classifies its trend:
sustained_rise / step_stable / spike_recovery / no_change / insufficient_data,
estimating the onset of any lasting or temporary change.

Method (stdlib only, deterministic):
  * inactive floor readings are separated from active readings by a
    log-space cluster split (with a 2-means fallback and a guard that a
    clean two-block split is a step, not a floor);
  * isolated sensor glitches are dropped;
  * the baseline is the trimmed median of the first 20% of the span and the
    departure threshold is baseline + max(12%, 2.5 robust sigmas);
  * a departure must be sustained (rolling median, a later elevated window,
    and a multi-day elevated run) so brief restart transients and lone
    glitches are rejected, while multi-day spikes are kept;
  * the onset is the midpoint of the gap between the last baseline reading
    and the first elevated reading (the true onset may fall in a gap);
  * the post-onset shape decides spike (peak then recovery), sustained
    rise (log-linear slope), or step (flat plateau); the brief's
    confirmation rules (counts and spans) decide insufficient_data.

Entrypoint: main.py reads every .in file in MAKEFUN_INPUT_DIR (default
/input) and writes the matching .out file in MAKEFUN_OUTPUT_DIR (default
/output). Each input is one UTF-8 JSON line/object with keys
"timestamps" and "values" (equal-length arrays); each output is one UTF-8
JSON line with keys "label" and "onset_time".
"""

import bisect
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad_sigma(xs, med=None):
    if not xs:
        return 0.0
    if med is None:
        med = median(xs)
    return 1.4826 * median([abs(x - med) for x in xs])


# ---------------------------------------------------------------- floor -----

def _two_means_split(logs):
    """1-D 2-means split of log values; returns split point (log) or None."""
    lo, hi = logs[0], logs[-1]
    if hi - lo < 0.35:
        return None
    c0, c1 = lo, hi
    g0 = g1 = None
    for _ in range(60):
        g0 = [x for x in logs if abs(x - c0) <= abs(x - c1)]
        g1 = [x for x in logs if abs(x - c0) > abs(x - c1)]
        if not g0 or not g1:
            return None
        n0 = sum(g0) / len(g0)
        n1 = sum(g1) / len(g1)
        if abs(n0 - c0) < 1e-12 and abs(n1 - c1) < 1e-12:
            break
        c0, c1 = n0, n1
    if not g0 or not g1:
        return None
    med0, med1 = median(g0), median(g1)
    if med1 - med0 < math.log10(2.5):
        return None
    # lower cluster must be tight (a floor, not half of a wide spread)
    s0 = sorted(g0)
    q1 = s0[len(s0) // 4]
    q3 = s0[(3 * len(s0)) // 4]
    if q3 - q1 > 0.25:
        return None
    if len(g0) < 2 or len(g0) > 0.7 * len(logs):
        return None
    return 0.5 * (max(g0) + min(g1))


def floor_split(ts, vs):
    """Return a log10 split point below which readings are inactive floor
    readings, or None when there is no floor cluster.

    Clusters are formed by gaps >= 0.25 dex in sorted log values; the floor
    is the lowest cluster when it sits far below the next cluster. A
    2-means fallback handles overlapping clusters (small gap)."""
    n = len(vs)
    if n < 4:
        return None
    logs = sorted(math.log10(v) for v in vs)
    split = None
    for j in range(n - 1):
        if logs[j + 1] - logs[j] >= 0.25:
            low_med = median(logs[:j + 1])
            up_med = median(logs[j + 1:])
            if up_med - low_med >= math.log10(1 / 0.35):
                split = 0.5 * (logs[j] + logs[j + 1])
            break
    if split is None:
        split = _two_means_split(logs)
    if split is None:
        return None
    # Guard: a clean two-block split with both blocks long is a step/rise,
    # not a floor -- unless the lower block is far below the upper block's
    # early level (a real floor is far below any active level).
    thr = 10.0 ** split
    low = [(t, v) for t, v in zip(ts, vs) if v < thr]
    up = [(t, v) for t, v in zip(ts, vs) if v >= thr]
    if len(low) >= 2 and len(up) >= 2:
        lmin, lmax = low[0][0], low[-1][0]
        umin, umax = up[0][0], up[-1][0]
        low_block = not any(umin < t < umax for t, _ in low)
        up_block = not any(lmin < t < lmax for t, _ in up)
        if low_block and up_block:
            span_u = umax - umin
            span_l = lmax - lmin
            if span_u >= 14.0 and span_l >= 10.0:
                early = [v for t, v in up if t <= umin + 0.25 * span_u]
                ratio = median(early) / max(median([v for _, v in low]), 1e-12)
                if ratio <= 8.0:
                    return None  # it is a step/rise, not a floor
    return split


# -------------------------------------------------------------- glitches ----

def remove_glitches(ts, vs):
    """Drop isolated single readings wildly off their neighbours."""
    n = len(vs)
    keep = [True] * n
    for i in range(n):
        nb = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < n:
                nb.append(vs[j])
        if len(nb) < 2:
            continue
        m = median(nb)
        if m <= 0:
            continue
        if vs[i] > 3.0 * m or vs[i] < m / 3.0:
            # isolated only: neighbours must agree with each other
            if max(nb) <= 1.6 * min(nb):
                keep[i] = False
    return [t for t, k in zip(ts, keep) if k], [v for v, k in zip(vs, keep) if k]


# ------------------------------------------------------------ classify -----

def classify(ts, vs):
    """Return (label, onset_time_or_None)."""
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    order = sorted(range(n), key=lambda i: ts[i])
    ts = [ts[i] for i in order]
    vs = [vs[i] for i in order]

    split = floor_split(ts, vs)
    if split is None:
        act_t, act_v = list(ts), list(vs)
    else:
        thr = 10.0 ** split
        act_t = [t for t, v in zip(ts, vs) if v >= thr]
        act_v = [v for t, v in zip(ts, vs) if v >= thr]

    n_act = len(act_t)
    # Rule A: fewer than 15 active readings (glitches still count).
    if n_act < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    # Shape analysis on glitch-cleaned active readings.
    ct, cv = remove_glitches(act_t, act_v)
    if len(ct) < 15:
        ct, cv = act_t, act_v
    span = ct[-1] - ct[0]

    # Baseline: first 20% of the span, trimmed of high outliers.
    edge = ct[0] + 0.20 * span
    base_win = [v for t, v in zip(ct, cv) if t <= edge]
    if len(base_win) < 5:
        base_win = cv[:5]
    base = median(base_win)
    sig = mad_sigma(base_win, base)
    for _ in range(2):
        cut = base + 2.5 * max(sig, 1e-9)
        trimmed = [v for v in base_win if v <= cut]
        if len(trimmed) >= 5:
            base = median(trimmed)
            sig = mad_sigma(trimmed, base)
        else:
            break
    if base <= 0:
        return "no_change", None
    thr = base + max(0.12 * base, 2.5 * sig)

    # Rolling median of 5 for the sustained-crossing scan.
    m = len(cv)
    roll = []
    for i in range(m):
        roll.append(median(cv[i:i + 5]))

    onset = None
    i = 0
    while i < m:
        if cv[i] > thr and roll[i] > thr:
            # A confirmed change needs >= 6 readings spanning >= 10 days
            # strictly before onset: skip candidates that lack that history
            # (early restart transients and lone glitches live here).
            pre_n = i
            pre_span = ct[i - 1] - ct[0] if i >= 2 else 0.0
            if pre_n >= 6 and pre_span >= 10.0:
                # Sustained start: first index at/after i where 2 of the
                # next 3 readings are above thr (a lone blip does not start
                # a run; a gradual rise finds its start a few readings on).
                s = None
                for k in range(i, min(i + 4, m)):
                    nxt3 = cv[k:k + 3]
                    if len(nxt3) >= 2 and sum(1 for x in nxt3 if x > thr) >= 2:
                        s = k
                        break
                if s is not None:
                    # Elevated run from s: count / span / peak, tolerating
                    # brief dips.
                    j = s
                    last_up = s
                    cnt = 0
                    dips = 0
                    peak_run = 0.0
                    while j < m:
                        if cv[j] > thr:
                            last_up = j
                            cnt += 1
                            dips = 0
                            if cv[j] > peak_run:
                                peak_run = cv[j]
                        else:
                            dips += 1
                            if dips > 2:
                                break
                        j += 1
                    run_span = ct[last_up] - ct[s]
                    # (A) the level stays elevated 3-14 days after the
                    # sustained start: a step/rise, or a spike long enough
                    # to fill that window. A 14-day window spans a weekly
                    # cycle, so a mere cycle peak fails it; if the window
                    # holds too few readings (a gap), fall back to the
                    # next few readings by index. (B)/(C) a short spike:
                    # several elevated readings over days with a clearly
                    # high peak. A brief restart transient fails all three:
                    # it decays within a few readings, spans under ~2 days,
                    # peaks low.
                    win_lo = bisect.bisect_left(ct, ct[s] + 3.0)
                    win_hi = bisect.bisect_right(ct, ct[s] + 14.0)
                    win = cv[win_lo:win_hi]
                    if len(win) >= 3:
                        acc_a = median(win) > thr
                    else:
                        after = cv[s + 3:s + 9]
                        acc_a = len(after) >= 3 and median(after) > thr
                    acc_b = cnt >= 4 and run_span >= 2.0 and peak_run >= 1.6 * base
                    acc_c = cnt >= 3 and run_span >= 3.5 and peak_run >= 1.6 * base
                    if acc_a or acc_b or acc_c:
                        # Onset is the midpoint of the gap between the last
                        # baseline reading and the first elevated reading:
                        # the true onset may fall in a gap, and the midpoint
                        # minimises the expected error inside that gap.
                        k = i - 1
                        while k >= 0 and cv[k] > thr:
                            k -= 1
                        if k >= 0:
                            onset = 0.5 * (ct[k] + ct[k + 1])
                        else:
                            onset = ct[i]
                        break
                    i = max(j, i + 1)
                    continue
        i += 1

    if onset is None:
        return "no_change", None

    pre = [(t, v) for t, v in zip(ct, cv) if t < onset]
    post = [(t, v) for t, v in zip(ct, cv) if t >= onset]
    # Confirmed-change requirements. A departure whose post group is just a
    # dense burst (span under a day) is sampling, not a change.
    if len(pre) < 6 or len(post) < 7:
        return "insufficient_data", None
    if pre[-1][0] - pre[0][0] < 10.0:
        return "insufficient_data", None
    if post[-1][0] - post[0][0] < 1.0:
        return "no_change", None
    if post[-1][0] - post[0][0] < 14.0:
        return "insufficient_data", None

    post_span = post[-1][0] - post[0][0]
    early_post = [v for t, v in post if t <= post[0][0] + 0.25 * post_span]
    late_post = [v for t, v in post if t >= post[-1][0] - 0.25 * post_span]
    early_med = median(early_post) if early_post else median([v for _, v in post])
    late_med = median(late_post) if late_post else early_med

    # Spike? Peak (max 3-reading rolling median anywhere after onset)
    # clearly above baseline, late level back near baseline, and either
    # the peak clearly exceeds the late level or the high plateau lasts
    # days (a step's brief overshoot is short-lived).
    roll3 = [median(cv[k:k + 3]) for k in range(len(cv))]
    peak = 0.0
    post_idx = [k for k, (t, v) in enumerate(zip(ct, cv)) if t >= onset]
    for k in post_idx:
        if roll3[k] > peak:
            peak = roll3[k]
    hi_idx = [k for k in post_idx if roll3[k] > 1.4 * base]
    peak_span = ct[hi_idx[-1]] - ct[hi_idx[0]] if hi_idx else 0.0
    if (peak >= 1.5 * base and late_med <= 1.3 * base
            and (peak >= 1.4 * late_med or peak_span >= 1.5)):
        return "spike_recovery", onset

    # Rise vs step: log-linear slope over the post-onset period.
    xs = [t for t, _ in post]
    ys = [math.log(max(v, 1e-12)) for _, v in post]
    n_p = len(xs)
    mx = sum(xs) / n_p
    my = sum(ys) / n_p
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx > 0 else 0.0
    total_rise = math.exp(slope * post_span) if post_span > 0 else 1.0
    if total_rise >= 1.4:
        return "sustained_rise", onset
    return "step_stable", onset


def solve_case(data):
    ts = data["timestamps"]
    vs = data["values"]
    # Defensive: keep only finite pairs and truncate to the shorter array.
    # The spec guarantees finite, equal-length inputs; this only guards
    # against a malformed case breaking the log/sort math below.
    pairs = [(float(t), float(v)) for t, v in zip(ts, vs)
             if math.isfinite(t) and math.isfinite(v)]
    if not pairs:
        return {"label": "insufficient_data", "onset_time": None}
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    label, onset = classify(ts, vs)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in files:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ans = solve_case(data)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
