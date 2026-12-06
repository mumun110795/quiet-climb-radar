#!/usr/bin/env python3
"""Quiet Climb Radar — pick the small games most likely to break out.

For every weekly snapshot in $MAKEFUN_INPUT_DIR this program scores each
eligible game (visits < 25000) with a blend of three percentile signals
computed inside the snapshot itself:

    score = 0.4 * pct(hazard) + 0.5 * pct(z) + 0.1 * pct(track)

  hazard  probability-style estimate that the recent trajectory covers the
          remaining gap to 100k visits within 30 days (shrunk log-slope
          projection against the platform growth rate);
  z       linear score of a logistic model fitted offline on past breakout
          weeks, restricted to fifteen stability-selected features of the
          46-wide feature vector (selection lambda=0.01, pi=0.8, B=50);
  track   a heuristic rank inside the game's own pool (brand-new games and
          mature games are ranked separately, then merged).

A quiet-week gate returns an empty list when the whole platform barely
moves; otherwise the list length follows the platform growth regime
(2 / 5 / 10 picks). Output is JSON {"ranked": [...]} per case, written to
$MAKEFUN_OUTPUT_DIR. Standard library only, fully deterministic.
"""

import json
import math
import os
import statistics
from collections import defaultdict

TARGET = 100000
ELIGIBLE_BELOW = 25000

# Fitted logistic model on the kept subset of the 46-wide feature vector.
# Kept positions: 0, 3, 6, 7, 8, 14, 15, 19, 24, 26, 31, 32, 40, 43, 44.
CENTER = [-3.350028, -3.334926, -1.928243, 4.728957, 4.704186,
          0.521258, 1.380974, 0.65837, 0.027106, 4.704186,
          1.06101, 1.189615, 5.822653, 2.797832, 1.124412]
SCALE = [1.665047, 1.64903, 2.068201, 1.591148, 1.558413,
         0.296769, 0.765048, 0.21494, 0.099432, 1.558413,
         0.474481, 0.847166, 1.593446, 7.552849, 5.304099]
WEIGHTS = [0.202353, 0.252151, 0.703352, 0.289604, 0.122358,
           0.596335, 0.278294, 0.697067, 0.948285, 0.122358,
           -0.488091, 0.575228, 0.598448, -1.202715, -1.190384]
BIAS = -4.263518408547252

# Hazard projection constants.
RHO, S0, TAU, H_EFF = 0.99, 0.25, 0.10, 8


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 == 1 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _log_slope(y):
    """Least-squares slope of y over its own indices, with residual scale
    and the slope's standard error. Returns (slope, resid_sd, se)."""
    m = len(y)
    xm = (m - 1) / 2.0
    ym = sum(y) / m
    sxx = sum((i - xm) ** 2 for i in range(m))
    if sxx <= 0:
        return 0.0, 0.5, 1.0
    sxy = sum((i - xm) * (v - ym) for i, v in enumerate(y))
    slope = sxy / sxx
    resid = [v - (ym + slope * (i - xm)) for i, v in enumerate(y)]
    sd = math.sqrt(sum(r * r for r in resid) / max(1, m - 2))
    return slope, sd, sd / math.sqrt(sxx)


def _percentiles(values):
    """Strict positional percentiles; ties keep the original order."""
    n = len(values)
    if n <= 1:
        return [0.5] * n
    order = sorted(range(n), key=lambda i: values[i])
    out = [0.0] * n
    for pos, i in enumerate(order):
        out[i] = pos / (n - 1)
    return out


# ---------------------------------------------------------------- features

def _drift_profile(games):
    """Day-over-day drift of the established pool (visits >= 25000, full
    14-day series): per-step median ratio and its spread, t = 1..13."""
    pool = [g for g in games
            if g["visits"] >= ELIGIBLE_BELOW
            and len(g.get("daily_visits") or []) >= 14]
    drift, spread = [], []
    for t in range(1, 14):
        rs = [g["daily_visits"][t] / g["daily_visits"][t - 1]
              for g in pool if g["daily_visits"][t - 1] > 0]
        drift.append(float(statistics.median(rs)) if rs else 1.0)
        spread.append(float(statistics.pstdev(rs)) if len(rs) > 1 else 0.5)
    return drift


def _excess(dv, drift):
    """Cumulative and last-3 excess growth of one series vs the drift."""
    total, last3 = [], []
    for t in range(1, min(14, len(dv))):
        if dv[t - 1] <= 0:
            continue
        e = dv[t] / dv[t - 1] - drift[t - 1]
        total.append(e)
        if t >= 11:
            last3.append(e)
    return sum(total), sum(last3)


def _kept_features(g, creator_peak_l3, drift):
    """The fifteen kept features of the 46-wide vector, in kept order."""
    dv = g["daily_visits"]
    n = len(dv)
    visits = g["visits"]
    gap = TARGET - visits
    head3 = sum(dv[:3])
    tail3 = sum(dv[-3:])
    mean3 = tail3 / 3.0
    last1 = dv[-1] if n else 0

    def proj_frac(rate):
        return math.log(max(rate * 30.0, 1e-9) / gap) if gap > 0 else 0.0

    pf1 = proj_frac(last1)
    nz3 = sum(1 for x in dv[-3:] if x > 0)
    pfa3 = proj_frac(tail3 / nz3 if nz3 else 0.0)

    if head3 > 0 and tail3 > 0:
        r = _clamp((mean3 / (head3 / 3.0)) ** (1.0 / 11.0), 0.90, 1.30)
    else:
        r = 1.0
    proj30 = mean3 * 30.0 if r == 1.0 else mean3 * r * (r ** 30 - 1.0) / (r - 1.0)
    proj_g = math.log(max(visits + proj30, 1.0) / TARGET)

    peak = max(dv) if dv else 0
    fade = (mean3 / peak) if peak > 0 else 0.0
    favshare = (g.get("favorites", 0) / visits) * 10.0 if visits > 0 else 0.0
    session = (g.get("avg_session_min") or 0.0) / 10.0

    nz_idx = [i for i, x in enumerate(dv) if x > 0]
    if len(nz_idx) >= 2:
        s_nz, _, _ = _log_slope([math.log1p(dv[i]) for i in nz_idx])
    else:
        s_nz = 0.0

    m3 = sum(dv[-3:]) / min(3, n) if n else 0.0
    if n >= 3 and dv[-3] > 0:
        d3 = dv[-2] / dv[-3]
    elif n >= 3 and dv[-2] > 0:
        d3 = 2.0
    else:
        d3 = 0.0
    prev1 = dv[-2] if n >= 2 else 0
    last1_prev = _clamp(last1 / max(prev1, 1), 0, 5)

    exc_cum, exc_l3 = _excess(dv, drift)

    return [pf1, pfa3, proj_g, math.log1p(last1), math.log1p(mean3),
            favshare, session, fade, s_nz, math.log1p(m3),
            _clamp(d3, 0, 4), last1_prev, creator_peak_l3, exc_cum, exc_l3]


# ---------------------------------------------------------------- hazard

def _cross_prob(dv, visits, g_plat):
    n = len(dv)
    m3 = sum(dv[-3:]) / min(3, n) if n else 0.0
    if m3 <= 0:
        return 0.0
    y = [math.log1p(x) for x in dv[-7:]]
    if len(y) >= 3:
        s, s_res, se = _log_slope(y)
    else:
        s, s_res, se = 0.0, 0.5, 1.0
    w = 1.0 / (se ** 2 + 1e-12)
    wp = 1.0 / (TAU ** 2)
    s_star = _clamp((s * w + g_plat * wp) / (w + wp), -0.6, 0.6)
    total, acc = 0.0, 0.0
    for t in range(1, 31):
        acc += RHO ** (t - 1)
        total += m3 * math.exp(s_star * acc)
    sd = math.sqrt(max(s_res, 0.05) ** 2 * H_EFF + S0 ** 2)
    gap = TARGET - visits
    return _phi((math.log(total) - math.log(max(gap, 1.0))) / sd)


# ---------------------------------------------------------------- track

def _is_faded_spike(daily, last3):
    if len(daily) < 4:
        return False
    peak = max(daily)
    if peak <= 0:
        return False
    idx = daily.index(peak)
    others = daily[:idx] + daily[idx + 1:]
    return peak > 3.0 * max(_median(others), 1.0) and last3 < 0.5 * peak


def _peak_isolation(daily):
    if len(daily) < 2:
        return 1.0
    peak = max(daily)
    if peak <= 0:
        return 1.0
    idx = daily.index(peak)
    neigh = []
    if idx > 0:
        neigh.append(daily[idx - 1])
    if idx + 1 < len(daily):
        neigh.append(daily[idx + 1])
    if not neigh:
        return 1.0
    return peak / max(_median(neigh), 1.0)


def _track_percentiles(members, weights):
    rank_sum = {p["id"]: 0.0 for p in members}
    for column, weight in weights.items():
        order = sorted(members, key=lambda p: (-p[column], p["id"]))
        for pos, p in enumerate(order):
            rank_sum[p["id"]] += weight * pos
    order = sorted(members, key=lambda p: (rank_sum[p["id"]], p["id"]))
    denom = max(len(members) - 1, 1)
    return {p["id"]: i / denom for i, p in enumerate(order)}


NEW_W = {"need": 2.0, "last3": 1.0, "favshare": 2.0, "session": 2.0}
MAT_W = {"growth": 2.0, "need": 2.0, "favshare": 1.0, "session": 1.0,
         "youth": 1.0}


def _track_scores(games):
    pool = []
    for g in games:
        visits = g.get("visits", 0)
        if visits >= ELIGIBLE_BELOW:
            continue
        daily = g.get("daily_visits") or []
        f3 = sum(daily[:3])
        l3 = sum(daily[-3:])
        f7 = sum(daily[:7])
        l7 = sum(daily[-7:])
        if _is_faded_spike(daily, l3):
            continue
        room = TARGET - visits
        need = ((l3 / 3.0) * 30.0) / room if (l3 > 0 and room > 0) else 0.0
        try:
            days = max(1, int(g.get("days_since_release") or 1))
        except (TypeError, ValueError):
            days = 1
        pool.append({
            "id": str(g.get("id")), "first3": f3, "last3": l3,
            "growth": (l7 / f7) if f7 > 0 else 0.0,
            "favshare": (g.get("favorites", 0) / visits) if visits > 0 else 0.0,
            "session": float(g.get("avg_session_min", 0.0)),
            "need": need, "youth": -days,
            "isolated": _peak_isolation(daily) > 2.0,
        })
    pct = {}
    for track, weights in (("new", NEW_W), ("mature", MAT_W)):
        members = [p for p in pool if (p["first3"] == 0) == (track == "new")]
        if members:
            pct.update(_track_percentiles(members, weights))
    for p in pool:
        if p["isolated"]:
            pct[p["id"]] = min(1.0, pct[p["id"]] + 0.25)
    return {p["id"]: 1.0 - pct[p["id"]] for p in pool}


# ---------------------------------------------------------------- solve

def solve(games):
    f3_all = sum(sum(g.get("daily_visits", [])[:3]) for g in games)
    l3_all = sum(sum(g.get("daily_visits", [])[-3:]) for g in games)
    f7_all = sum(sum(g.get("daily_visits", [])[:7]) for g in games)
    l7_all = sum(sum(g.get("daily_visits", [])[-7:]) for g in games)
    g3 = (l3_all / 3.0) / max(f3_all / 3.0, 1.0)
    g77 = ((l7_all - f7_all) / f7_all) if f7_all > 0 else (1.0 if l7_all > 0 else 0.0)
    if g3 < 1.08 and g77 < 0.07:
        return []
    g_plat = math.log(max(g3, 1e-9)) / 11.0 if g3 > 0 else 0.0

    elig = [g for g in games if g.get("visits", 0) < ELIGIBLE_BELOW]
    if not elig:
        return []

    by_creator = defaultdict(list)
    for g in games:
        by_creator[g.get("creator")].append(g)
    creator_peak = {
        c: math.log1p(max(sum(x["daily_visits"][-3:]) for x in members))
        for c, members in by_creator.items()
    }
    drift = _drift_profile(games)
    track = _track_scores(games)

    ids, hazards, zs = [], [], []
    for g in elig:
        feats = _kept_features(g, creator_peak[g.get("creator")], drift)
        z = BIAS + sum(WEIGHTS[j] * (feats[j] - CENTER[j]) / SCALE[j]
                       for j in range(len(WEIGHTS)))
        ids.append(g["id"])
        hazards.append(_cross_prob(g["daily_visits"], g["visits"], g_plat))
        zs.append(z)
    ph = _percentiles(hazards)
    pz = _percentiles(zs)
    pt = _percentiles([track.get(i, -1.0) for i in ids])
    scored = [(ids[i], 0.4 * ph[i] + 0.5 * pz[i] + 0.1 * pt[i])
              for i in range(len(ids))]
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    k = 2 if g3 < 1.28 else (5 if g3 < 1.48 else 10)
    return [game_id for game_id, _ in scored[:k]]


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outdir, exist_ok=True)
    for name in sorted(os.listdir(indir)):
        if not name.endswith(".in"):
            continue
        out_path = os.path.join(outdir, name[:-3] + ".out")
        try:
            with open(os.path.join(indir, name), encoding="utf-8") as fh:
                data = json.load(fh)
            picks = solve(data["games"])
        except Exception:
            picks = []
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump({"ranked": picks}, fh)
        except OSError:
            continue


if __name__ == "__main__":
    main()
