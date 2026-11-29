#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input)
with keys "timestamps" (elapsed days) and "values" (amplitudes), and
writes one JSON line per matching .out file in MAKEFUN_OUTPUT_DIR
(default /output) with keys "label" and "onset_time".

Method (all in log10 space, where level changes are multiplicative):
  1. Split off low inactive/floor readings by clustering sorted log
     values at large gaps, keeping a low cluster only when it looks
     like floor (very low vs. the active mass, and interleaved in time
     with active readings or much more sparsely sampled).
  2. Drop isolated sensor glitches with a tight-neighbour median test.
  3. Apply rules A (fewer than 15 active readings) and B (active span
     under 14 days) -> insufficient_data.
  4. Scan for the first sustained upward departure: the median of the
     first few readings after a candidate onset must clear the local
     baseline by a margin a negligible drift cannot reach, most of
     them must be elevated, and the upper quartile must move too (so a
     mere change in the mix of recurring operating levels is not a
     change). A candidate only counts as confirmed with >=6 readings
     before it spanning >=10 days and >=7 readings at/after it
     spanning >=14 days.
  5. Classify the confirmed change from its post-onset shape: late
     level back near baseline after a multi-reading, multi-day peak
     -> spike_recovery; late level still clearly above the first
     post-onset level (or rising late) -> sustained_rise; otherwise
     a persistent new plateau -> step_stable. A brief elevation that
     decays within a couple of days is a restart transient, not a
     change. Onset is the midpoint of the gap bracketing the first
     departure (backtracked a few readings while they stay elevated).
  6. With no confirmed change, rule C: a clear departure confined to
     the last 2-5 elevated readings, whose tail is under 7 days old,
     -> insufficient_data; otherwise no_change.
Only the Python standard library is used. Deterministic, O(n log n).
"""

import bisect
import json
import math
import os
import statistics

GAP = 0.18          # log10 gap that separates value clusters
FLOOR_RATIO = 0.30  # low cluster median / active median at most this
SHIFT = 0.055       # log10 median shift that counts as a departure
DRIFT = 0.04        # log10 shift a negligible drift can reach
LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def med(xs):
    return statistics.median(xs)


def pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(q * (len(s) - 1))))]


def clusters(t, y):
    """Split sorted log values at large gaps -> [(vals, times)] low to high."""
    order = sorted(range(len(y)), key=lambda i: y[i])
    out, cur = [], [order[0]]
    for a, b in zip(order, order[1:]):
        if y[b] - y[a] >= GAP:
            out.append(cur)
            cur = []
        cur.append(b)
    out.append(cur)
    res = []
    for c in out:
        res.append((med([y[i] for i in c]),
                    sorted(t[i] for i in c), [y[i] for i in c]))
    return res


def floor_evidence(low, high):
    """Is the low cluster floor rather than an earlier baseline?

    low/high are (median, times, vals). Floor readings are interleaved
    with active ones, or sampled much more sparsely than them; a real
    earlier baseline occupies its own dense, contiguous block.
    """
    lt, ht = low[1], high[1]
    overlap = min(lt[-1], ht[-1]) - max(lt[0], ht[0]) > 0
    both_sides = lt[0] < ht[len(ht) // 2] < lt[-1]
    d_low = len(lt) / max(lt[-1] - lt[0], 1.0)
    d_high = len(ht) / max(ht[-1] - ht[0], 1.0)
    # Activity ended and floor readings run to the end: the low
    # cluster sits much later in time, reaches the series end, and is
    # at least 10x below the active level. (A genuine step ends high,
    # so its low cluster never reaches the end after the high one.)
    span = max(lt[-1], ht[-1]) - min(lt[0], ht[0])
    late_floor = (statistics.median(lt) - statistics.median(ht)
                  > 0.2 * span and lt[-1] >= ht[-1]
                  and 10 ** (low[0] - high[0]) <= 0.10)
    return overlap or both_sides or d_low < 0.6 * d_high or late_floor


def active_mask(t, y):
    """True for active readings; False for low inactive/floor readings."""
    cls = clusters(t, y)
    if len(cls) == 1:
        return [True] * len(t)
    # Reference cluster: the one holding the most readings.
    ref = max(range(len(cls)), key=lambda i: (len(cls[i][1]), cls[i][0]))
    # If the reference itself is a low floor cluster, move up one.
    while ref + 1 < len(cls):
        up = cls[ref + 1]
        gap = min(up[2]) - max(cls[ref][2])
        if (gap >= GAP and 10 ** (cls[ref][0] - up[0]) <= FLOOR_RATIO
                and len(up[1]) >= 8
                and floor_evidence(cls[ref], up)):
            ref += 1
        else:
            break
    keep = [False] * len(cls)
    keep[ref] = True
    for i in range(ref + 1, len(cls)):
        keep[i] = True  # higher values: step-up, spike, or glitch
    # Walk down from the reference; stop at the first floor-like cluster.
    inc_med = [cls[i][0] for i in range(ref, len(cls)) if keep[i]]
    inc_t = [x for i in range(ref, len(cls)) if keep[i] for x in cls[i][1]]
    for i in range(ref - 1, -1, -1):
        lo, hi = cls[i], (med(inc_med), inc_t, [])
        gap = min(cls[i + 1][2]) - max(cls[i][2])
        if (gap >= GAP
                and 10 ** (cls[i][0] - med(inc_med)) <= FLOOR_RATIO
                and floor_evidence(lo, hi)):
            break
        keep[i] = True
        inc_med.append(cls[i][0])
        inc_t.extend(cls[i][1])
    # Map clusters back to reading indices.
    order = sorted(range(len(y)), key=lambda i: y[i])
    mask = [True] * len(t)
    pos = 0
    for ci, c in enumerate(cls):
        for _ in c[1]:
            mask[order[pos]] = keep[ci]
            pos += 1
    return mask


def deglitch(t, y):
    """Drop isolated readings far from tight neighbours (sensor glitches)."""
    n = len(y)
    keep = [True] * n
    for i in range(n):
        nb = [y[j] for j in range(max(0, i - 3), min(n, i + 4)) if j != i]
        if len(nb) >= 4 and max(nb) - min(nb) < 0.30 \
                and abs(y[i] - med(nb)) > 0.35:
            keep[i] = False
    return keep


def shape_of(j, t, y):
    """Classify a candidate onset at index j. Returns (label, onset_idx),
    (None, j) for a transient, or ('unconfirmed', j) when a clear
    departure lacks the readings/span to confirm it."""
    n = len(y)
    post_n = n - j
    post_span = t[-1] - t[j]
    if j < 6 or t[j - 1] - t[0] < 10:
        return "unconfirmed", j
    if post_n < 7 or post_span < 14:
        post_med = med(y[j:])
        elev = sum(1 for x in y[j:] if x > med(y[max(0, j - 20):j]) + DRIFT)
        if post_med - med(y[max(0, j - 20):j]) >= SHIFT and elev >= 5:
            return "unconfirmed", j
        return None, j
    pre = y[max(0, j - 20):j]
    m0 = med(pre)
    # Local windows after onset (a baseline cycle swings back within
    # days; a real change does not). One bounded pass: stop 35 days out.
    mid_win, late_win, pk_win = [], [], []
    for k in range(j, n):
        dt = t[k] - t[j]
        if dt > 35:
            break
        pk_win.append(y[k])
        if 7 <= dt <= 21:
            mid_win.append(y[k])
        if 14 <= dt <= 35:
            late_win.append(y[k])
    # Peak within the first five weeks after onset.
    peak = max(med(pk_win[k:k + 4])
               for k in range(max(0, len(pk_win) - 3))) if len(pk_win) >= 4 \
        else med(pk_win)
    s = bisect.bisect_left(t, t[j] + 0.75 * (t[-1] - t[j]), j)
    late = med(y[s:]) if n - s >= 5 else med(y[-7:])
    mid2 = med(mid_win) if len(mid_win) >= 4 else med(y[j:j + 7])
    # Consecutive clearly-elevated readings from the first one above
    # a threshold halfway toward the peak: recovery readings near
    # baseline must not join the run and dilute its level.
    thresh = m0 + max(DRIFT, 0.3 * (peak - m0))
    r = j
    while r < n and y[r] <= thresh:
        r += 1
    run, k = 0, r
    while k < n and y[k] > thresh:
        run += 1
        k += 1
    run_span = (t[k - 1] - t[r]) if run else 0.0
    run_med = med(y[r:r + run]) if run else m0
    recovered = (late - m0) < 0.5 * (peak - m0) and (late - m0) < 0.13 \
        and (peak - m0) >= 0.065
    # A genuine spike is a strong, multi-reading, multi-day elevation
    # that then recovers; a cycle swing peaks far lower than this, and
    # a restart transient lasts only a couple of days.
    if recovered and (peak - m0) >= 0.12 and (run_med - m0) >= 0.08 \
            and run >= 4 and run_span >= 2.5:
        return "spike_recovery", j
    if recovered and run < 4:
        return None, j  # brief elevation: restart transient
    # Persistence: the level a week or more after onset must stay up.
    persist = None
    if len(mid_win) >= 4:
        persist = med(mid_win)
    elif len(late_win) >= 4:
        persist = med(late_win)
    else:
        after = []
        for k in range(j, n):
            if t[k] - t[j] >= 7:
                after.append(y[k])
                if len(after) >= 30:
                    break
        if len(after) >= 3:
            persist = med(after)
    if persist is not None and persist - m0 < DRIFT:
        return None, j  # elevation decayed: transient / cycle swing
    if late - m0 < DRIFT and (persist is None or persist - m0 < DRIFT):
        return None, j  # elevation did not persist
    # Late slope over the second half of the post-onset readings.
    half = y[j + (n - j) // 2:]
    h0, h1 = med(half[:max(1, len(half) // 2)]), med(half[-5:])
    span = max(t[-1] - t[j + (n - j) // 2], 1.0)
    slope = (h1 - h0) / span
    if late - mid2 >= 0.10 or (slope >= 0.004 and late - mid2 >= 0.05):
        return "sustained_rise", j
    return "step_stable", j


def classify(t, v):
    y = [math.log10(x) for x in v]
    act = active_mask(t, y)
    at = [t[i] for i in range(len(t)) if act[i]]
    ay = [y[i] for i in range(len(t)) if act[i]]
    # Rules A / B use all active readings, glitches included.
    if len(at) < 15 or at[-1] - at[0] < 14:
        return "insufficient_data", None
    keep = deglitch(at, ay)
    ct = [at[i] for i in range(len(at)) if keep[i]]
    cy = [ay[i] for i in range(len(ay)) if keep[i]]
    n = len(cy)
    # Rolling 4-reading medians, computed once for the history guards.
    roll4 = [med(cy[k:k + 4]) for k in range(max(0, n - 3))]
    unconfirmed = False
    j = 6
    while j <= n - 7:
        if j < 6 or ct[j - 1] - ct[0] < 10:
            j += 1
            continue
        pre = cy[max(0, j - 20):j]
        m0 = med(pre)
        shift = med(cy[j:j + 4]) - m0
        if shift < 0.042:
            j += 1
            continue
        # First-week window (by time, not by count, capped): a gap
        # right after onset must not drag recovery readings in.
        wk = []
        for k in range(j, n):
            if ct[k] - ct[j] > 7 or len(wk) >= 12:
                break
            wk.append(cy[k])
        post7 = wk if len(wk) >= 3 else cy[j:j + 7]
        p75 = pct(post7, 0.75) - pct(pre, 0.75)
        elev = sum(1 for x in post7 if x > m0 + 0.03)
        need = 3 if len(post7) >= 4 else len(post7)
        ok = shift >= SHIFT and p75 >= 0.035 and elev >= need \
            and elev >= 2
        if not ok:
            # Slow start: a strong rise over the next three weeks counts,
            # but the first week must already sit clearly above baseline
            # (otherwise a later change gets blamed on an early wobble).
            later = []
            for k in range(j, n):
                if ct[k] - ct[j] > 21 or len(later) >= 25:
                    break
                later.append(cy[k])
            elev2 = sum(1 for x in cy[j:j + 5] if x > m0 + DRIFT)
            if len(later) >= 7 and med(later) - m0 >= 0.10 and elev >= 2 \
                    and med(cy[j:j + 7]) - m0 >= 0.05 and elev2 >= 3:
                ok = True
        if ok:
            # Historical guards: the departure must clear the baseline's
            # own high-water mark (85th percentile of rolling 4-reading
            # medians before the candidate) and beat the baseline's own
            # variability (its 15th-85th rolling-median range). Baseline
            # cycles swing within that band; a real change leaves it.
            hist = roll4[:max(0, j - 3)]
            h90 = pct(hist, 0.85) if len(hist) >= 5 else \
                (max(hist) if hist else m0)
            later = []
            for k in range(j, n):
                if ct[k] - ct[j] > 21 or len(later) >= 40:
                    break
                later.append(cy[k])
            week = []
            for k in range(j, n):
                if ct[k] - ct[j] > 7 or len(week) >= 25:
                    break
                week.append(cy[k])
            # A spike recovers, so its 21-day median is baseline; judge
            # the departure by the best of the first week / three weeks.
            latermed = max(med(week) if len(week) >= 4 else med(cy[j:]),
                          med(later) if len(later) >= 7 else med(cy[j:]))
            if med(cy[j:j + 7]) - h90 < 0.02 or latermed - h90 < 0.035:
                ok = False
            if ok and len(hist) >= 8:
                rng = pct(hist, 0.85) - pct(hist, 0.15)
                if latermed - m0 < rng + 0.02 \
                        or med(cy[j:j + 7]) - m0 < 0.04:
                    ok = False
        if not ok:
            j += 1
            continue
        label, jj = shape_of(j, ct, cy)
        if label == "unconfirmed":
            unconfirmed = True
            break
        if label is not None:
            # Backtrack while readings stay clearly elevated (at the
            # departure's own level, not merely above the local median,
            # so a cycle high phase is not mistaken for the onset).
            j0 = jj
            steps = 0
            while j0 > 6 and steps < 8 and ct[j0 - 1] - ct[0] >= 10 \
                    and cy[j0 - 1] > m0 + SHIFT:
                j0 -= 1
                steps += 1
            onset = 0.5 * (ct[j0 - 1] + ct[j0])
            onset = min(max(onset, t[0]), t[-1])
            return label, onset
        j += 1  # transient: keep scanning (the next onset may be near)
    if unconfirmed:
        return "insufficient_data", None
    # Rule C: a clear departure confined to the last 2-5 elevated readings.
    base = cy[:-8] if n > 16 else cy
    m_all = med(base)
    k = 0
    while k < n and cy[n - 1 - k] > m_all + DRIFT:
        k += 1
    if 2 <= k <= 5:
        tail = cy[n - k:]
        if med(tail) - m_all >= 0.065:
            early = med(cy[:max(1, n // 4)])
            if abs(med(tail) - early) >= 0.05:
                first_tail = ct[n - k]
                pre_t = max(x for x in at if x < first_tail)
                mid = 0.5 * (pre_t + first_tail)
                if at[-1] - mid < 7:
                    return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        return
    for name in names:
        stem = name[:-3]
        label, onset = "insufficient_data", None
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
                data = json.loads(fh.read())
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            if len(t) >= 4 and len(t) == len(v):
                label, onset = classify(t, v)
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
