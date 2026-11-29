"""Vibration trend classification and onset estimation (make.fun), V2.
Log-amplitude, rules-first, stdlib only, deterministic.
"""
import bisect, json, math, os, sys

def med(a):
    a = sorted(a); n = len(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])

def kmeans2(xs):
    xs = sorted(xs)
    lo, hi = xs[len(xs) // 10], xs[(9 * len(xs)) // 10]
    if hi <= lo:
        return None
    c0, c1 = lo, hi
    for _ in range(50):
        g0 = [x for x in xs if abs(x - c0) <= abs(x - c1)]
        g1 = [x for x in xs if abs(x - c0) > abs(x - c1)]
        if not g0 or not g1:
            return None
        n0, n1 = sum(g0) / len(g0), sum(g1) / len(g1)
        if abs(n0 - c0) < 1e-12 and abs(n1 - c1) < 1e-12:
            break
        c0, c1 = n0, n1
    thr = 0.5 * (max(g0) + min(g1)) if max(g0) < min(g1) else 0.5 * (c0 + c1)
    return g0, g1, thr

def fguard(t, v, thr, lmax, umed):
    # Accept a floor split when the low cluster is a small fraction of the
    # upper median, or the two groups interleave in time.
    lt = [tj for tj, vj in zip(t, v) if math.log(vj) <= thr]
    ut = [tj for tj, vj in zip(t, v) if math.log(vj) > thr]
    inter = bool(lt and ut and max(lt) > min(ut) + 0.25 * (max(ut) - min(ut)))
    return lmax <= 0.20 * umed or inter

def find_floor(t, v):
    lv = [math.log(x) for x in v]
    mlv = med(lv)
    for pool in (lv, [x for x in lv if x < mlv]):
        if len(pool) < 4:
            continue
        r = kmeans2(pool)
        if not r:
            continue
        g0, g1, thr = r
        if len(g0) < 2 or min(g1) - max(g0) < 0.30:
            continue
        if fguard(t, v, thr, math.exp(max(g0)), math.exp(med(g1))):
            return math.exp(thr)
    # Fallback: 2-means seeds from the 10th/90th percentiles, so when active
    # readings are under ~10% no split is found (rule A cases). The largest
    # log-gap finds that split.
    s = sorted(lv)
    bg, bi = 0.0, -1
    for i in range(9, len(s) - 5):  # upper group >= 5 readings: fewer than
        g = s[i + 1] - s[i]  # that is a glitch cluster, not an active regime
        if g > bg:
            bg, bi = g, i
    if bi >= 0 and bg >= 0.30:
        thr = 0.5 * (s[bi] + s[bi + 1])
        if fguard(t, v, thr, math.exp(s[bi]), math.exp(med(s[bi + 1:]))):
            return math.exp(thr)
    return None

def pref(a):
    s = [0.0]
    for x in a:
        s.append(s[-1] + x)
    return s

def blocks(tt, lv, t0, W):
    d = {}
    for tj, y in zip(tt, lv):
        d.setdefault(int((tj - t0) // W), []).append((tj, y))
    bt, bv, bc = [], [], []
    for b in d.values():
        bt.append(med([x[0] for x in b])); bv.append(med([x[1] for x in b])); bc.append(len(b))
    return bt, bv, bc

def fsq(S1, S2, i, j):
    c = j - i
    if c <= 0:
        return 0.0
    s = S1[j] - S1[i]
    return (S2[j] - S2[i]) - s * s / c

def split2(tt, lv):
    # Best flat/flat split over time-block medians (smoothed over 3 blocks),
    # or None when no split meets the confirmation gates.
    if len(tt) < 15:
        return None
    span = tt[-1] - tt[0]
    if span < 14:
        return None
    bt, bv, bc = blocks(tt, lv, tt[0], max(2.0, span / 24.0))
    B = len(bt)
    if B < 3:
        return None
    sv2 = [sum(bv[max(0, i - 1):min(B, i + 2)]) / len(bv[max(0, i - 1):min(B, i + 2)]) for i in range(B)]
    S1, S2 = pref(sv2), pref([x * x for x in sv2])
    tot = fsq(S1, S2, 0, B)
    best = None
    for k in range(1, B):
        pre_n = bisect.bisect_left(tt, bt[k]); post_n = len(tt) - pre_n
        if pre_n < 6 or post_n < 7:
            continue
        if tt[pre_n - 1] - tt[0] < 10 or tt[-1] - tt[pre_n] < 14:
            continue
        f = fsq(S1, S2, 0, k) + fsq(S1, S2, k, B)
        if best is None or f < best[0]:
            best = (f, k)
    if best is None:
        return None
    f, k = best
    imp = (tot - f) / tot if tot > 0 else 0.0
    jump = abs(med(sv2[k:]) - med(sv2[:k]))
    return k, imp, jump, bt, bv, bc, sv2

def solve(A, rhs):
    n = len(rhs)
    M = [row[:] + [rhs[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-12:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][cc] * x[cc] for cc in range(r + 1, n))) / M[r][r]
    return x

def quad_kink(tt, lv):
    # Argmin kink tau of y = a + b*min(t,tau) + c*u + d*u^2, u=(t-tau)+,
    # over fine block medians (~48 blocks, so a direct search is fast).
    span = tt[-1] - tt[0]
    bt, bv, _ = blocks(tt, lv, tt[0], max(1.5, span / 48.0))
    B = len(bt)
    if B < 6:
        return None
    best = None
    for j in range(2, B - 2):
        tau = bt[j]
        A = [[0.0] * 4 for _ in range(4)]
        rhs = [0.0] * 4
        syy = 0.0
        for ti, yi in zip(bt, bv):
            u = ti - tau
            if u < 0:
                u = 0.0
            x = (1.0, min(ti, tau), u, u * u)
            syy += yi * yi
            for a in range(4):
                rhs[a] += x[a] * yi
                for c in range(4):
                    A[a][c] += x[a] * x[c]
        beta = solve(A, rhs)
        if beta is None:
            continue
        sse = syy - sum(beta[i] * rhs[i] for i in range(4))
        if best is None or sse < best[1]:
            best = (tau, sse)
    return best[0] if best else None

def tailw(sv2, bt, k, ps):
    return [sv2[i] for i in range(k, len(bt)) if bt[i] >= bt[-1] - 0.25 * ps]

def spike(tt, lv):
    # Raw-run spike: >=3 readings above baseline+0.20 (one dip allowed),
    # peak above +0.35, span >=1 day, last reading well below the peak,
    # recovery after it, calm pre-window, >=6 readings spanning >=10 days
    # before the run, and the series ending back at baseline.
    if len(tt) < 15:
        return None
    b = med(sorted(lv)[:max(3, int(0.6 * len(lv)))])
    thr = b + 0.20
    tail = [x for tj, x in zip(tt, lv) if tj >= tt[0] + 0.75 * (tt[-1] - tt[0])]
    if len(tail) >= 3 and med(tail) > b + 0.30:
        return None
    i, n = 0, len(tt)
    while i < n:
        if lv[i] > thr:
            j = i
            dips = 0
            while j < n:
                if lv[j] > thr:
                    j += 1
                elif dips < 1 and j + 1 < n and lv[j + 1] > thr:
                    dips += 1
                    j += 1
                else:
                    break
            run = [k for k in range(i, j) if lv[k] > thr]
            peak = max((lv[k] for k in run), default=-99)
            if len(run) >= 3 and peak > b + 0.35 and tt[run[-1]] - tt[run[0]] >= 1.0 \
                    and lv[run[-1]] <= peak - 0.15 and i >= 6 and tt[i - 1] - tt[0] >= 10.0:
                a_end = bisect.bisect_right(tt, tt[run[-1]] + 40.0, j, n)
                after = list(range(j, a_end))
                if len(after) >= 3 and tt[after[-1]] - tt[after[0]] >= 5.0 \
                        and med([lv[k] for k in after]) <= b + 0.25:
                    pre = [k for k in range(max(0, i - 6), i)]
                    if len(pre) >= 3 and med([lv[k] for k in pre]) <= b + 0.15:
                        return tt[run[0]]
            i = j
        else:
            i += 1
    return None

def sustained(tt, lv, b, level, frac=0.25, need=5):
    thr = b + frac * (level - b)
    for ii in range(len(tt)):
        if lv[ii] > thr:
            if ii < 6 or tt[ii - 1] - tt[0] < 10.0:
                continue
            nxt = lv[ii:ii + need]
            if len(nxt) == need and all(x > thr for x in nxt):
                return tt[ii]
    return None

def ctail(tt, lv):
    # Rule C: 2-5 elevated active readings at the very end, last active
    # minus midpoint(last pre-departure, first tail) < 7 days.
    if len(lv) <= 6:
        return None
    b = med(lv[:-6])
    run = []
    for i in range(len(lv) - 1, -1, -1):
        if lv[i] > b + 0.20:
            run.append(i)
        else:
            break
    run.reverse()
    if len(run) < 2 or len(run) > 5:
        return None
    i0 = run[0]
    t_first = tt[i0]
    t_last_pre = tt[i0 - 1] if i0 > 0 else tt[0]
    if tt[-1] - 0.5 * (t_last_pre + t_first) >= 7:
        return None
    if lv[run[-1]] - b < 0.5 * (lv[run[0]] - b):
        return None
    pre_tail = lv[max(0, i0 - 6):i0]
    if pre_tail and abs(med(pre_tail) - b) >= 0.15:
        return None
    tail_level = med([lv[i] for i in run])
    for i in range(0, max(0, i0 - 4)):
        w = lv[i:i + 5]
        if len(w) == 5 and abs(med(w) - tail_level) <= 0.15:
            return None
    return run

def strong(tt, lv):
    # True when a flat/flat split is a confirmed departure (same strength
    # gates as classify): is there an earlier confirmed change before the
    # rule C tail?
    r = split2(tt, lv)
    return r is not None and r[1] >= 0.30 and r[2] >= 0.18

def rule_c(tt, lv):
    if ctail(tt, lv) is not None:
        return 'insufficient_data', None
    return 'no_change', None

def classify(t, v):
    fthr = find_floor(t, v)
    A = [(tj, vj) for tj, vj in zip(t, v) if fthr is None or vj > fthr]
    if len(A) < 15:
        return 'insufficient_data', None
    if A[-1][0] - A[0][0] < 14:
        return 'insufficient_data', None
    tt = [x[0] for x in A]; lv = [math.log(x[1]) for x in A]
    # Rule C first: a tail-only departure is insufficient data, unless an
    # earlier confirmed change exists (checked without the tail).
    ct = ctail(tt, lv)
    if ct is not None and not strong(tt[:ct[0]], lv[:ct[0]]):
        return 'insufficient_data', None
    sp = spike(tt, lv)
    if sp is not None:
        return 'spike_recovery', min(max(sp, t[0]), t[-1])
    r = split2(tt, lv)
    if r is None:
        return rule_c(tt, lv)
    k, imp, jump, bt, bv, bc, sv2 = r
    B = len(bt)
    S1, S2 = pref(sv2), pref([x * x for x in sv2])
    def sf(i, j):
        return fsq(S1, S2, i, j)
    if imp < 0.30 or jump < 0.18:
        return rule_c(tt, lv)
    b = med(sv2[:k])
    post_vals = sv2[k:]
    p = max(post_vals)
    post_raw = [lv[i] for i in range(len(tt)) if tt[i] >= bt[k]]
    if len(post_raw) >= 3:
        rm = [med(post_raw[i:i + 3]) for i in range(len(post_raw) - 2)]
        p = max(p, max(rm))
    post_span = bt[-1] - bt[k]
    e_raw = sorted(lv[i] for i in range(len(tt)) if tt[i] >= bt[-1] - 0.25 * post_span)
    e = med(e_raw) if len(e_raw) >= 3 else post_vals[-1]
    qb = [sv2[i] for i in range(k, B) if bt[k] + 0.35 * post_span <= bt[i] <= bt[k] + 0.60 * post_span]
    if len(qb) < 2:
        qb = [sv2[i] for i in range(k, B) if bt[i] <= bt[k] + 0.60 * post_span]
    q = med(qb) if qb else post_vals[0]
    if p - b < 0.18:
        return rule_c(tt, lv)
    end_ratio = (e - b) / (p - b) if p > b else 1.0
    if end_ratio <= 0.40:
        thr = b + 0.5 * (p - b)
        hi = [i for i in range(k, B) if sv2[i] > thr]
        lab = 'step_stable'
        if hi:
            hspan = bt[hi[-1]] - bt[hi[0]]
            hcnt = sum(bc[i] for i in hi)
            if hspan >= 2 or hcnt >= 3:
                lab = 'spike_recovery'
    elif e - q > 0.15:
        lab = 'sustained_rise'
    else:
        lab = 'step_stable'
        if B - k >= 5:  # second upward departure in the post region
            tot2 = sf(k, B)
            best2 = None
            for j in range(k + 2, B - 1):
                if bt[j] - bt[k] < 5:
                    continue
                f2 = sf(k, j) + sf(j, B)
                if best2 is None or f2 < best2[0]:
                    best2 = (f2, j)
            if best2 is not None:
                f2, j = best2
                imp2 = (tot2 - f2) / tot2 if tot2 > 0 else 0.0
                lvl1 = med(sv2[k:j]); lvl2 = med(sv2[j:])
                if imp2 >= 0.30 and lvl2 - lvl1 >= 0.20:
                    w2 = tailw(sv2, bt, k, post_span)
                    end_lvl = med(w2) if w2 else lvl2
                    btw = [x for ti, x in zip(tt, lv) if bt[k] <= ti < bt[j]]
                    fhi = sum(x > lvl2 - 0.15 for x in btw) / len(btw) if btw else 0.0
                    if end_lvl >= lvl2 - 0.12 and fhi < 0.20:
                        lab = 'sustained_rise'
                        fs = sustained(tt, lv, b, lvl1, 0.15, 3)
                        if fs is not None:
                            return 'sustained_rise', min(max(fs, t[0]), t[-1])
    onset = refine(tt, lv, bt, k, b, p, lab)
    onset = min(max(onset, t[0]), t[-1])
    return lab, onset

def refine(tt, lv, bt, k, b, p, lab):
    s0 = 0.5 * (bt[k - 1] + bt[k])
    if lab == 'sustained_rise':
        tau = quad_kink(tt, lv)
        return tau if tau is not None else s0
    W2 = max(7.0, 0.30 * (tt[-1] - s0))
    lo_t, hi_t = s0 - W2, s0 + W2
    idx = [i for i in range(len(tt)) if lo_t <= tt[i] <= hi_t]
    if len(idx) < 6:
        return s0
    Wf = max(1.0, (hi_t - lo_t) / 48.0)
    fbt, fbv, _ = blocks([tt[i] for i in idx], [lv[i] for i in idx], lo_t, Wf)
    FB = len(fbt)
    if FB < 4:
        return s0
    S1, S2 = pref(fbv), pref([x * x for x in fbv])
    pts = []
    for j in range(2, FB - 1):
        pts.append((fbt[j], fsq(S1, S2, 0, j) + fsq(S1, S2, j, FB)))
    mn = min(f for _, f in pts)
    am = min(range(len(pts)), key=lambda i: pts[i][1])
    lo_i = am
    while lo_i > 0 and pts[lo_i - 1][1] <= 1.15 * mn:
        lo_i -= 1
    hi_i = am
    while hi_i < len(pts) - 1 and pts[hi_i + 1][1] <= 1.15 * mn:
        hi_i += 1
    onset = 0.5 * (pts[lo_i][0] + pts[hi_i][0])
    if lab == 'step_stable':
        fs = sustained(tt, lv, b, p)
        if fs is not None:
            return fs
        return onset
    return onset

def main():
    idir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    odir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(odir, exist_ok=True)
    for name in sorted(os.listdir(idir)):
        if not name.endswith('.in'):
            continue
        try:
            d = json.load(open(os.path.join(idir, name), encoding='utf-8'))
            lab, on = classify(d['timestamps'], d['values'])
        except Exception:
            lab, on = 'insufficient_data', None
        with open(os.path.join(odir, name[:-3] + '.out'), 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'label': lab, 'onset_time': round(on, 4) if on is not None else None}, separators=(',', ':')) + '\n')

if __name__ == '__main__':
    main()
