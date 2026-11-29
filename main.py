#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line per .in file in MAKEFUN_INPUT_DIR (default /input)
with keys "timestamps" (elapsed days, strictly increasing) and "values"
(positive amplitudes), and writes one UTF-8 JSON line per matching .out file
in MAKEFUN_OUTPUT_DIR (default /output) with keys "label" and "onset_time".

Method (all in log10 space, where level changes are multiplicative):
  1. Split off low inactive "floor" readings by clustering log-values on
     gaps, plus a time-interleaving test for on/off cycling patterns.
  2. Drop isolated single-reading glitches (kept for the rule A/B counts).
  3. Apply the insufficient_data rules A (few active readings) and B (short
     active span), then look for a sustained upward departure from the early
     baseline; a departure only at the very end with 2-5 elevated readings
     inside 7 days is rule C.
  4. Classify a confirmed departure: tail back at baseline -> spike_recovery;
     otherwise compare a two-level (step) fit with a broken-line (rise) fit
     by L1 loss; the better fit wins. Onset is the fitted split / kink, or
     the bracket midpoint for a spike.
Deterministic: no randomness, no wall-clock use, fixed iteration order.
Standard library only.
"""

import json
import math
import os
import sys

LOG10 = math.log10


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad_sigma(xs, med):
    devs = [abs(x - med) for x in xs]
    return 1.4826 * median(devs)


def floor_mask(logvals, times):
    """True where the reading is an inactive floor reading. Clusters
    log-values on gaps > 0.15 dex. A cluster is floor if its median is
    under 0.15x the median of the largest cluster (a low inactive level),
    or if it is a lower cluster recurring in at least three separate time
    blocks interleaved with higher readings (an on/off cycling pattern)."""
    n = len(logvals)
    keep = [True] * n
    if n < 4:
        return keep
    order = sorted(range(n), key=lambda i: logvals[i])
    clusters = []
    cur = [order[0]]
    for a, b in zip(order, order[1:]):
        if logvals[b] - logvals[a] > 0.15:
            clusters.append(cur)
            cur = [b]
        else:
            cur.append(b)
    clusters.append(cur)
    if len(clusters) == 1:
        return keep
    sizes = [len(c) for c in clusters]
    big = clusters[sizes.index(max(sizes))]
    ref = median([logvals[i] for i in big])
    thresh = ref + LOG10(0.12)
    # If the largest cluster is also the lowest and a higher cluster sits
    # far above it, the largest cluster is the inactive floor of a case
    # whose active span is short (rule B), and the reference is the
    # largest higher cluster. Guard: if the low cluster surrounds the
    # higher one in time (readings before and after it), the higher one
    # is a spike on a baseline, not the active level, so do not override.
    low = clusters[0]
    if big is low:
        higher = [c for c in clusters if c is not low]
        if higher:
            hi = max(higher, key=len)
            hi_med = median([logvals[i] for i in hi])
            if ref < hi_med + LOG10(0.12):
                hi_times = [times[i] for i in hi]
                lo_times = [times[i] for i in low]
                surrounds = min(lo_times) < min(hi_times) and \
                    max(lo_times) > max(hi_times)
                if not surrounds:
                    big = hi
                    ref = hi_med
                    thresh = ref + LOG10(0.12)
    label = [0] * n
    for ci, c in enumerate(clusters):
        for i in c:
            label[i] = ci
    meds = [median([logvals[i] for i in c]) for c in clusters]
    for ci, c in enumerate(clusters):
        if c is big:
            continue
        med = meds[ci]
        if med < thresh:
            for i in c:
                keep[i] = False
            continue
        if med < ref - 0.15:
            # True on/off cycling: the lower level is repeatedly
            # re-entered from a HIGHER level (the series switches back
            # and forth). A pre-change level that merely precedes a
            # higher level (a step) is entered from above never, even
            # though floor readings break it into several runs.
            enters = 0
            for i in range(1, n):
                if label[i] == ci and label[i - 1] != ci \
                        and meds[label[i - 1]] > med:
                    enters += 1
            if enters >= 3:
                for i in c:
                    keep[i] = False
    return keep


def glitch_mask(times, logvals):
    """True where the reading is an isolated glitch: it deviates from both
    neighbours by > 0.5 dex in the same direction while the neighbours agree
    within 0.3 dex."""
    n = len(logvals)
    bad = [False] * n
    if n < 3:
        return bad
    for i in range(1, n - 1):
        a, b, c = logvals[i - 1], logvals[i], logvals[i + 1]
        if abs(b - a) > 0.5 and abs(b - c) > 0.5 and abs(a - c) < 0.3:
            if (b - a) * (b - c) > 0:
                bad[i] = True
    if abs(logvals[0] - logvals[1]) > 0.6 and n > 2 and \
            abs(logvals[1] - logvals[2]) < 0.3:
        bad[0] = True
    if abs(logvals[-1] - logvals[-2]) > 0.6 and n > 2 and \
            abs(logvals[-2] - logvals[-3]) < 0.3:
        bad[-1] = True
    return bad


def _solve3(M, r):
    """Solve a 3x3 linear system by Gaussian elimination; None if singular."""
    A = [M[0][:] + [r[0]], M[1][:] + [r[1]], M[2][:] + [r[2]]]
    for c in range(3):
        p = c
        for rr in range(c + 1, 3):
            if abs(A[rr][c]) > abs(A[p][c]):
                p = rr
        if abs(A[p][c]) < 1e-12:
            return None
        A[c], A[p] = A[p], A[c]
        for rr in range(c + 1, 3):
            f = A[rr][c] / A[c][c]
            for cc in range(c, 4):
                A[rr][cc] -= f * A[c][cc]
    beta = [0.0, 0.0, 0.0]
    for c in range(2, -1, -1):
        s = A[c][3]
        for j in range(c + 1, 3):
            s -= A[c][j] * beta[j]
        beta[c] = s / A[c][c]
    return beta


def _broken3_sums(times, ys):
    n = len(ys)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    py2 = [0.0] * (n + 1)
    for i in range(n):
        t = times[i]
        y = ys[i]
        pt[i + 1] = pt[i] + t
        pt2[i + 1] = pt2[i] + t * t
        py[i + 1] = py[i] + y
        pty[i + 1] = pty[i] + t * y
        py2[i + 1] = py2[i] + y * y
    return pt, pt2, py, pty, py2


def _broken3_fit(times, ys, sums, k):
    """Least-squares fit of y = a + b*t + c*max(0, t-tau) at kink index k.
    Returns (sse, a, b, c) or None."""
    pt, pt2, py, pty, py2 = sums
    n = len(ys)
    tau = times[k]
    cnt = n - k
    tot_t = pt[n]
    tot_t2 = pt2[n]
    tot_y = py[n]
    tot_ty = pty[n]
    tot_y2 = py2[n]
    st = tot_t - pt[k]
    st2 = tot_t2 - pt2[k]
    sy = tot_y - py[k]
    sty = tot_ty - pty[k]
    su = st - cnt * tau
    suu = st2 - 2.0 * tau * st + cnt * tau * tau
    suy = sty - tau * sy
    stu = st2 - tau * st
    M = [[n, tot_t, su], [tot_t, tot_t2, stu], [su, stu, suu]]
    beta = _solve3(M, [tot_y, tot_ty, suy])
    if beta is None:
        return None
    a, b, c = beta
    sse = tot_y2 - (a * tot_y + b * tot_ty + c * suy)
    return (sse, a, b, c)


def _l1_of_broken(times, ys, tau, a, b, c):
    return sum(abs(y - (a + b * t + (c * (t - tau) if t > tau else 0.0)))
               for y, t in zip(ys, times))


def l1_rise(times, ys):
    """Best broken-line (rise) fit: y = a + b*t + c*max(0, t-tau), c > 0,
    so a drifting baseline does not drag the kink early. Returns
    (best_l1_loss, best_k, level_at_kink, post_slope, late_k) where late_k
    is the latest kink whose L2 SSE is within 5% of the best -- the loss
    surface is flat for gradual rises and the true onset is where the fast
    rise begins, not where a gentle drift starts. Returns None if no
    rising kink fits."""
    n = len(ys)
    if n < 13:
        return None
    sums = _broken3_sums(times, ys)
    scored = []
    for k in range(6, n - 6):
        fit = _broken3_fit(times, ys, sums, k)
        if fit is None:
            continue
        sse, a, b, c = fit
        if c <= 0.0005:
            continue
        scored.append((sse, k, a, b, c))
    if not scored:
        return None
    scored.sort()
    best_sse = scored[0][0]
    late_k = None
    for sse, k, a, b, c in scored:
        if sse <= best_sse * 1.05:
            if late_k is None or k > late_k:
                late_k = k
    cand = set(k for _, k, _, _, _ in scored[:5])
    if late_k is not None:
        cand.add(late_k)
    step = max(1, (n - 12) // 16)
    for k in range(6, n - 6, step):
        cand.add(k)
    best = None
    for k in sorted(cand):
        fit = _broken3_fit(times, ys, sums, k)
        if fit is None:
            continue
        _, a, b, c = fit
        if c <= 0:
            continue
        loss = _l1_of_broken(times, ys, times[k], a, b, c)
        if best is None or loss < best[0]:
            best = (loss, k, a + b * times[k], b + c)
    if best is None:
        return None
    return (best[0], best[1], best[2], best[3], late_k)


def _linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return (my - b * mx, b)


def rise_onset(ct, cy, base, dep, rise_fit):
    """Onset of a sustained rise. The broken-line kink is biased early for
    value-linear rises (concave in log space) and late for exponential
    ones, so back-extrapolate the clearly-risen segment to the baseline:
    fit a line in value space and in log space, take the space that fits
    the risen segment better in relative terms, and use where its line
    crosses the baseline. On a tie, use the broken-line late kink."""
    n = len(ct)
    late_k = rise_fit[4] if rise_fit[4] is not None else rise_fit[1]
    fallback = ct[late_k]
    if dep is None or dep >= n - 3:
        return fallback
    # Fit only the early part of the risen segment (the first third of
    # the post-departure readings): for a two-stage or decelerating
    # rise the later part is steeper/flatter than the onset region, and
    # a line fitted to the whole segment back-extrapolates past the
    # true onset. The early part is closest to where the rise begins.
    m = max(6, (n - dep) // 3)
    seg_t = ct[dep:dep + m]
    seg_y = cy[dep:dep + m]
    seg_v = [10.0 ** y for y in seg_y]
    fv = _linfit(seg_t, seg_v)
    fl = _linfit(seg_t, seg_y)
    if fv is None or fl is None:
        return fallback
    av, bv = fv
    al, bl = fl
    if bv <= 0 or bl <= 0:
        return fallback
    med_v = median(seg_v)
    if med_v <= 0:
        return fallback
    res_v = sum(abs(v - (av + bv * t)) for v, t in zip(seg_v, seg_t)) \
        / len(seg_v) / med_v
    res_l = sum(abs(y - (al + bl * t)) for y, t in zip(seg_y, seg_t)) \
        / len(seg_y) * math.log(10.0)
    base_lin = 10.0 ** base
    lo = ct[rise_fit[1]]
    hi = ct[dep]
    t_v = (base_lin - av) / bv
    t_l = (base - al) / bl
    t_v = min(max(t_v, lo), hi)
    t_l = min(max(t_l, lo), hi)
    if res_v <= res_l:
        return t_v
    return t_l


def l1_two_level(times, ys):
    """Best two-constant split by L1 loss. Returns (loss, k, pre_med,
    post_med) with k the first post-change index, or None."""
    n = len(ys)
    if n < 13:
        return None
    s1 = [0.0] * (n + 1)
    s2 = [0.0] * (n + 1)
    for i, y in enumerate(ys):
        s1[i + 1] = s1[i] + y
        s2[i + 1] = s2[i] + y * y
    scored = []
    for k in range(6, n - 6):
        a = s1[k]
        b = s1[n] - a
        sse = (s2[k] - a * a / k) + ((s2[n] - s2[k]) - b * b / (n - k))
        scored.append((sse, k))
    scored.sort()
    cand = set(k for _, k in scored[:5])
    step = max(1, (n - 12) // 16)
    for k in range(6, n - 6, step):
        cand.add(k)
    best = None
    for k in sorted(cand):
        # Rank candidates by L1 loss around the L2 means (O(1) levels
        # from the prefix sums); the exact medians are computed once,
        # for the winning split only, so this stays linear in n.
        pre = s1[k] / k
        post = (s1[n] - s1[k]) / (n - k)
        loss = sum(abs(y - pre) for y in ys[:k])
        loss += sum(abs(y - post) for y in ys[k:])
        if best is None or loss < best[0]:
            best = (loss, k, pre, post)
    if best is None:
        return None
    _, k, _, _ = best
    return (best[0], k, median(ys[:k]), median(ys[k:]))


def classify(times, values):
    n = len(times)
    if n == 0:
        return "insufficient_data", None
    logvals = [LOG10(v) if v > 0 else -12.0 for v in values]

    # --- active readings: drop the low inactive floor ---
    keep = floor_mask(logvals, times)
    at = [t for t, k in zip(times, keep) if k]
    ay = [y for y, k in zip(logvals, keep) if k]
    na = len(at)
    if na < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # --- glitches: kept for counts/spans, dropped for shape ---
    bad = glitch_mask(at, ay)
    ct = [t for t, b in zip(at, bad) if not b]
    cy = [y for y, b in zip(ay, bad) if not b]
    nc = len(ct)
    if nc < 15:
        return "insufficient_data", None

    # --- early baseline and noise scale. The early window can hold a
    # restart transient (a few high readings) or two alternating operating
    # levels, so cluster it and take the largest cluster: a transient is a
    # small cluster, and alternating levels split into two clusters, so
    # the baseline and the noise scale come from within one level. The
    # noise scale also uses successive differences inside the cluster,
    # which a short transient barely moves. The window is also capped in
    # time: after inactive floor readings are removed, the first 20% of
    # readings can span most of the series and swallow a later change. ---
    k0 = max(8, nc // 5)
    k0 = min(k0, nc)
    t_span = ct[-1] - ct[0]
    if t_span > 0 and ct[k0 - 1] - ct[0] > 0.30 * t_span:
        cut = ct[0] + 0.30 * t_span
        k1 = sum(1 for t in ct[:k0] if t <= cut)
        if k1 >= 6:
            k0 = k1
    early = cy[:k0]
    eorder = sorted(range(len(early)), key=lambda i: early[i])
    eclusters = []
    cur = [eorder[0]]
    for a, b in zip(eorder, eorder[1:]):
        if early[b] - early[a] > 0.15:
            eclusters.append(cur)
            cur = [b]
        else:
            cur.append(b)
    eclusters.append(cur)
    big = max(eclusters, key=len)
    ebase = [early[i] for i in sorted(big)]
    if len(ebase) >= 4:
        m0 = median(ebase)
        diffs = [abs(ebase[i + 1] - ebase[i]) for i in range(len(ebase) - 1)]
        sig_d = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.02
        band = max(0.08, 3.0 * sig_d)
        if band > 0.25:
            band = 0.25
        kept = [y for y in ebase if abs(y - m0) <= band]
        if len(kept) >= 4:
            base = median(kept)
            sig = max(sig_d, mad_sigma(kept, base))
        else:
            base = m0
            sig = sig_d
    else:
        m0 = median(early)
        diffs = [abs(early[i + 1] - early[i]) for i in range(len(early) - 1)]
        sig_d = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.02
        band = max(0.08, 3.0 * sig_d)
        if band > 0.25:
            band = 0.25
        kept = [y for y in early if abs(y - m0) <= band]
        if len(kept) >= 4:
            base = median(kept)
            sig = max(sig_d, mad_sigma(kept, base))
        else:
            base = m0
            sig = sig_d
    if sig < 0.02:
        sig = 0.02
    elif sig > 0.12:
        sig = 0.12
    thr = max(0.06, 2.5 * sig)

    # --- helpers used by the departure scan and the spike branch ---
    # The elevated run starting at the first elevated reading at or after
    # start (single-reading dips bridged, so one spike is one run).
    def elev_run(start):
        i = start
        while i < nc and cy[i] <= base + thr:
            i += 1
        if i >= nc:
            return None, None
        first = i
        last = i
        gap = 0
        i += 1
        while i < nc:
            if cy[i] > base + thr:
                last = i
                gap = 0
            else:
                gap += 1
                if gap >= 2:
                    break
            i += 1
        return first, last

    # Peak level of an elevated run: the highest 3-reading window median
    # inside it. A spike's peak stands above a recurring level's peak
    # even when their medians coincide.
    def seg_peak(f, l):
        if f is None or l is None:
            return None
        best = None
        for i in range(f, l + 1):
            w = sorted(cy[i:min(i + 3, l + 1)])
            if len(w) >= 2:
                m = w[len(w) // 2] if len(w) % 2 == 1 else 0.5 * (w[0] + w[1])
                if best is None or m > best:
                    best = m
        return best

    # Does any OTHER elevated segment reach (nearly) the same peak as the
    # segment starting at f? If so the level recurs: it is an operating
    # level, not a one-off spike.
    def peak_recurs(f, l):
        pk = seg_peak(f, l)
        if pk is None:
            return False
        i = 0
        while i < nc:
            g, h = elev_run(i)
            if g is None:
                break
            if not (h < f or g > l):
                i = h + 2
                continue
            other = seg_peak(g, h)
            if other is not None and abs(other - pk) < 0.05:
                return True
            i = h + 2
        return False

    # --- departure scan, from index start. Rolling 5-median: the window
    # median must be elevated, and at least 3 of the next 7 readings
    # must be elevated too, so a single-reading glitch cannot fire it
    # while a short spike (3-4 readings) still can. A restart transient
    # at the very start or after a long gap must persist a few readings
    # later, not just in the first window. ---
    def find_dep(start):
        W = 5
        for i in range(max(0, start), nc - W + 1):
            win = sorted(cy[i:i + W])
            if win[W // 2] > base + thr:
                nxt = cy[i:i + 7]
                if len(nxt) < 4 or \
                        sum(1 for y in nxt if y > base + thr) < 3:
                    continue
                gap_before = (ct[i] - ct[i - 1]) if i > 0 else 0.0
                if i < 5 or gap_before > 7.0:
                    later = cy[i + 3:i + 10]
                    if len(later) < 4 or median(later) <= base + 0.5 * thr:
                        continue
                return i
        return None

    W = 5
    dep = find_dep(0)
    if dep is None:
        # Rule C can hide here: a departure of only 2-5 readings at the
        # very end never lifts a 5-reading window median, so check the
        # trailing readings directly. A decaying tail is a restart
        # transient, not a departure.
        m = 0
        for i in range(nc - 1, -1, -1):
            if cy[i] > base + thr:
                m += 1
            else:
                break
        if 2 <= m <= 5:
            first = nc - m
            if first > 0:
                mid = 0.5 * (ct[first - 1] + ct[first])
                tail_vals = cy[first:]
                if ct[-1] - mid < 7.0 and tail_vals[-1] > base + 0.10:
                    return "insufficient_data", None
        # Backstop: a small step in noisy data may never lift a 5-reading
        # window over thr, but the two-level / broken-line fits over the
        # whole series can still see it. Accept only a clear, significant
        # level shift, so pure noise does not become a change.
        step0 = l1_two_level(ct, cy)
        rise0 = l1_rise(ct, cy)
        med_all = median(cy)
        flat0 = sum(abs(y - med_all) for y in cy)
        if step0 is None and rise0 is None:
            return "no_change", None
        s_loss = step0[0] if step0 else float("inf")
        r_loss = rise0[0] if rise0 else float("inf")
        if min(s_loss, r_loss) > 0.95 * flat0:
            return "no_change", None
        if rise0 is not None and r_loss < 0.98 * s_loss:
            k = rise0[4] if rise0[4] is not None else rise0[1]
            pre = rise0[2]
            post = median(cy[-max(5, nc // 6):])
            se = 1.2533 * sig * math.sqrt(1.0 / max(1, k) +
                                         1.0 / max(1, nc - k))
            if post - pre > max(0.05, 3.5 * se):
                return "sustained_rise", ct[k]
            return "no_change", None
        if step0 is not None:
            k = step0[1]
            pre = step0[2]
            post = step0[3]
            se = 1.2533 * sig * math.sqrt(1.0 / k + 1.0 / (nc - k))
            if post - pre > max(0.05, 3.5 * se):
                onset = 0.5 * (ct[k - 1] + ct[k]) if 0 < k < nc else ct[k]
                return "step_stable", onset
        return "no_change", None

    # --- rule C at the very tail, independent of where dep fired. Kept
    # as a flag: an earlier confirmed change wins over it, but a
    # departure that turns out not to be a confirmed change leaves it
    # standing. ---
    trail_m = 0
    for i in range(nc - 1, -1, -1):
        if cy[i] > base + thr:
            trail_m += 1
        else:
            break
    trail_c = False
    if 2 <= trail_m <= 5 and nc - trail_m > 0:
        first = nc - trail_m
        mid = 0.5 * (ct[first - 1] + ct[first])
        tail_vals = cy[first:]
        if ct[-1] - mid < 7.0 and tail_vals[-1] > base + 0.10:
            trail_c = True

    # A rejected temporary elevation (a cycle block, a blip)
    # must not kill a later real change: re-scan after it and retry.
    while True:
        # --- rule C: departure only at the very end, 2-5 elevated readings ---
        run_first, run_last = elev_run(dep)
        tail_idx = list(range(run_first, run_last + 1)) \
            if run_first is not None else []
        post_n = nc - dep
        post_span = ct[-1] - ct[dep]
        if post_n < 7 or post_span < 14.0:
            # A modest elevation here is a temporary operating level at
            # the end, not a rule-C departure (a genuine C tail rises
            # 2-4x, well above this bar): look for a later departure.
            run_peak = seg_peak(run_first, run_last)
            if run_peak is not None and run_peak < base + 0.25:
                dep2 = find_dep(run_last + 1) if run_last is not None \
                    else None
                if dep2 is None:
                    return "no_change", None
                dep = dep2
                continue
            cnt = len([i for i in tail_idx if cy[i] > base + thr])
            # Rule C is exactly 2-5 elevated tail readings. A departure
            # with more elevated readings is well evidenced even when
            # dep fired late and the post-dep window looks short: fall
            # through to the fits, which see the whole series.
            if 2 <= cnt <= 5:
                dpos = None
                for j, y in enumerate(ay):
                    if y > base + thr:
                        dpos = j
                        break
                if dpos is not None and dpos > 0:
                    mid = 0.5 * (at[dpos - 1] + at[dpos])
                    last_med = median(cy[-min(2, len(cy)):])
                    if last_med > base + 0.5 * thr:
                        if at[-1] - mid < 7.0:
                            return "insufficient_data", None
                    else:
                        return "no_change", None
            # cnt < 2 (a blip) or cnt > 5 (well evidenced): the fits decide.
            pass

        # --- tail recovery -> spike? ---
        tail_n = max(5, nc // 6)
        tail_med = median(cy[-tail_n:])
        rec_tol = max(0.08, 2.0 * sig)
        if abs(tail_med - base) <= rec_tol:
            peak = max(median(cy[i:i + W]) for i in range(dep, nc - W + 1)) \
                if nc - dep >= W else max(cy[dep:])
            if peak > base + max(0.10, 2.0 * sig):
                first = run_first if run_first is not None else dep
                last = run_last if run_last is not None else dep
                span_days = ct[last] - ct[first]
                rec_n = sum(1 for y in cy[last + 1:] if y <= base + rec_tol)
                # A recurring operating level also rises and recovers; it
                # is not a spike. It shows up as another elevated segment
                # whose PEAK reaches the departure run's peak.
                recur = False
                if span_days > 21.0:
                    recur = True
                elif peak_recurs(first, last):
                    recur = True
                elev_n = sum(1 for i in tail_idx if cy[i] > base + thr)
                if elev_n >= 3 and span_days >= 2.0 and rec_n >= 3 \
                        and not recur:
                    onset = 0.5 * (ct[first - 1] + ct[first]) if first > 0 \
                        else ct[first]
                    return "spike_recovery", onset
            # The tail recovered but this elevation was not a spike: it
            # was a temporary level or a blip. Look for a later departure
            # before giving up.
            dep2 = find_dep(run_last + 1) if run_last is not None else None
            if dep2 is None:
                return ("insufficient_data", None) if trail_c \
                    else ("no_change", None)
            dep = dep2
            continue

        # --- step vs sustained rise: L1 model comparison ---
        step = l1_two_level(ct, cy)
        rise = l1_rise(ct, cy)
        med_all = median(cy)
        flat_loss = sum(abs(y - med_all) for y in cy)
        if step is None and rise is None:
            return ("insufficient_data", None) if trail_c \
                else ("no_change", None)
        step_loss = step[0] if step else float("inf")
        rise_loss = rise[0] if rise else float("inf")
        if min(step_loss, rise_loss) > 0.97 * flat_loss:
            return ("insufficient_data", None) if trail_c \
                else ("no_change", None)
        if rise is not None and rise_loss < 0.95 * step_loss:
            # A rise that stops rising and sits flat to the end is a step:
            # the level just after the transition must still be well below
            # the end level. A genuinely slow or decelerating rise still
            # clears this bar; a post-ramp plateau does not.
            late_n = max(5, nc // 8)
            end_med = median(cy[-late_n:])
            if step is not None:
                k = step[1]
                # the second half of the window after the split: well past a
                # short ramp, so a step's plateau shows up as flat while a
                # rise is still well below the end level there.
                lo = k + late_n // 2
                mid_med = median(cy[lo:k + late_n]) if k + late_n <= nc \
                    else median(cy[lo:]) if lo < nc else median(cy[k:])
                if end_med - mid_med < max(0.03, 1.0 * sig):
                    pass  # flat from just after the transition: a step
                else:
                    onset = rise_onset(ct, cy, base, dep, rise)
                    return "sustained_rise", onset
            else:
                onset = rise_onset(ct, cy, base, dep, rise)
                return "sustained_rise", onset
        if step is not None:
            k = step[1]
            # A step along a finite ramp puts the L1 split mid-ramp; walk back
            # to where the transition begins: readings still clearly above the
            # pre level, bounded in count and time so baseline noise cannot
            # drag the onset far back.
            pre = step[2]
            back_thr = pre + max(0.04, 1.5 * sig)
            j = k
            while j - 1 >= 0 and k - (j - 1) <= 8 and \
                    ct[k - 1] - ct[j - 1] <= 7.0 and cy[j - 1] > back_thr:
                j -= 1
            k = j
            onset = 0.5 * (ct[k - 1] + ct[k]) if 0 < k < nc else ct[k]
            return "step_stable", onset
        k = rise[4] if rise[4] is not None else rise[1]
        return "sustained_rise", ct[k]


def run_one(data):
    times = [float(t) for t in data["timestamps"]]
    values = [float(v) for v in data["values"]]
    label, onset = classify(times, values)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = times[0]
        onset = min(max(onset, times[0]), times[-1])
        onset = round(float(onset), 4)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        try:
            result = run_one(data)
        except Exception:
            result = {"label": "no_change", "onset_time": None}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(result, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
