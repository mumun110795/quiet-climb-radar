#!/usr/bin/env python3
"""Quiet Climb Radar — breakout shortlist for one weekly snapshot.

For every snapshot file in the input directory this program ranks the
still-small games (visits < 25000) by how likely they are to climb past
100k visits within the next month, and writes the top names, one per
line, to the matching output file.

The ranking blends three percentile signals computed inside the
snapshot itself:

  * a hazard estimate — the probability that a game's recent daily
    trajectory, extrapolated with a shrunk growth slope, covers the
    remaining distance to 100k;
  * a logistic model over per-game shape features plus two "excess
    growth" features that compare a game's day-to-day ratios against
    the drift of the snapshot's established (already big) games.  Only
    the fifteen features that survived stability selection carry
    weights; the fitted constants are baked in below;
  * a heuristic track score that ranks newcomers and mature games
    inside separate pools by need, growth and engagement shares.

A platform-wide gate suppresses the list entirely on dead weeks, and
the list length follows the platform's aggregate growth regime
(2 / 5 / 10 entries).  Standard library only, fully deterministic.
"""

import json
import math
import os

# ----------------------------------------------------------------------
# Fitted logistic constants (kept-feature subset, standardised inputs).
# KEPT positions index the 46-wide feature vector: 0..42 are the base
# per-game features in canonical order, 43/44/45 are the excess-growth
# features (cumulative, last-3-days, z-scored).
# ----------------------------------------------------------------------
KEPT = [0, 3, 6, 7, 8, 14, 15, 19, 24, 26, 31, 32, 40, 43, 44]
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

TARGET = 100000          # breakout threshold in visits
SMALL = 25000            # eligibility ceiling in visits
GATE_G3 = 1.08           # dead-week gate: platform 3-day growth
GATE_G77 = 0.07          # dead-week gate: platform 7-day drift
REGIME_CUTS = (1.28, 1.48)   # g3 boundaries between list regimes
REGIME_SIZES = (2, 5, 10)    # list length per regime


# ----------------------------------------------------------------------
# Small numeric helpers
# ----------------------------------------------------------------------
def _median(values):
    """Median with the two-middle average for even counts."""
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _trend(ys):
    """Least-squares slope of a short series plus residual statistics.

    Returns (slope, resid_sd, slope_se).  Series shorter than three
    points cannot support residual estimates, so they fall back to
    (0.0, 0.5, 1.0).
    """
    m = len(ys)
    if m < 3:
        return 0.0, 0.5, 1.0
    xm = (m - 1) / 2.0
    ym = sum(ys) / m
    sxx = sum((i - xm) ** 2 for i in range(m))
    sxy = sum((i - xm) * (v - ym) for i, v in enumerate(ys))
    slope = sxy / sxx if sxx > 0 else 0.0
    resid = [v - (ym + slope * (i - xm)) for i, v in enumerate(ys)]
    rsd = math.sqrt(sum(r * r for r in resid) / max(1, m - 2))
    se = rsd / math.sqrt(sxx) if sxx > 0 else 1.0
    return slope, rsd, se


def _plain_slope(ys):
    """Least-squares slope for any series length (0 when degenerate)."""
    m = len(ys)
    if m == 0:
        return 0.0
    xm = (m - 1) / 2.0
    ym = sum(ys) / m
    sxx = sum((i - xm) ** 2 for i in range(m))
    if sxx <= 0:
        return 0.0
    return sum((i - xm) * (v - ym) for i, v in enumerate(ys)) / sxx


def _percentile_ranks(values):
    """Strict percentile positions inside the list: the smallest value
    gets 0, the largest gets 1, ties keep their original order."""
    n = len(values)
    if n <= 1:
        return [0.5] * n
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    for pos, i in enumerate(order):
        ranks[i] = pos / (n - 1)
    return ranks


# ----------------------------------------------------------------------
# Platform aggregates: growth ratios over the whole snapshot
# ----------------------------------------------------------------------
def _platform(games):
    head3 = sum(sum((g.get("daily_visits") or [])[:3]) for g in games)
    tail3 = sum(sum((g.get("daily_visits") or [])[-3:]) for g in games)
    head7 = sum(sum((g.get("daily_visits") or [])[:7]) for g in games)
    tail7 = sum(sum((g.get("daily_visits") or [])[-7:]) for g in games)
    g3 = (tail3 / 3.0) / max(head3 / 3.0, 1.0)
    if head7 > 0:
        g77 = (tail7 - head7) / head7
    else:
        g77 = 1.0 if tail7 > 0 else 0.0
    return g3, g77


# ----------------------------------------------------------------------
# Per-game feature vector (43 base features, canonical order)
# ----------------------------------------------------------------------
def _window_stats(daily):
    n = len(daily)
    head3 = sum(daily[:3])
    tail3 = sum(daily[-3:])
    head7 = sum(daily[:7])
    tail7 = sum(daily[-7:])
    return n, head3, tail3, head7, tail7


def _features(game, creator_ctx):
    """Build the 43 base features for one eligible game.

    creator_ctx maps a creator name to a tuple of aggregates over all
    of that creator's games in the snapshot: (game count, first-3-days
    visit sum, last-3-days visit sum, largest last-3-days sum).
    """
    daily = game.get("daily_visits") or []
    visits = game["visits"]
    n, head3, tail3, head7, tail7 = _window_stats(daily)
    mean3 = tail3 / 3.0
    mean7 = tail7 / 7.0
    last = daily[-1] if n else 0
    prev = daily[-2] if n >= 2 else 0
    days = game.get("days_since_release") or 0
    gap = TARGET - visits

    # --- reach projections -------------------------------------------
    def reach(rate):
        if gap <= 0:
            return 0.0
        return math.log(max(rate * 30.0, 1e-9) / gap)

    nz3 = sum(1 for x in daily[-3:] if x > 0)
    nz7 = sum(1 for x in daily[-7:] if x > 0)
    rate3 = tail3 / nz3 if nz3 else 0.0
    rate7 = tail7 / nz7 if nz7 else 0.0
    life_rate = visits / days if days > 0 else 0.0

    if head3 > 0 and tail3 > 0:
        step = (mean3 / (head3 / 3.0)) ** (1.0 / 11.0)
    else:
        step = 1.0
    step = _clamp(step, 0.90, 1.30)
    if step == 1.0:
        proj30 = mean3 * 30.0
    else:
        proj30 = mean3 * step * (step ** 30 - 1.0) / (step - 1.0)
    proj_g = math.log(max(visits + proj30, 1.0) / TARGET)

    # --- shape of the recent week ------------------------------------
    logs7 = [math.log1p(x) for x in daily[-7:]]
    slope, resid_sd, slope_se = _trend(logs7)
    log_slope = _clamp(_plain_slope(logs7), -0.6, 0.6)
    if n >= 7:
        prev4 = sum(daily[-7:-3]) / 4.0
    elif n > 3:
        prev4 = sum(daily[:-3]) / max(1, n - 3)
    else:
        prev4 = 0.0
    if prev4 > 0:
        accel_raw = mean3 / prev4
    else:
        accel_raw = 2.0 if mean3 > 0 else 0.0
    accel = _clamp(math.log(max(accel_raw, 1e-9)), -2.0, 2.0)

    peak = max(daily) if daily else 0
    med = _median(daily)
    total = sum(daily)
    favshare = (game["favorites"] / visits) if visits > 0 else 0.0

    # --- nonzero-day structure ---------------------------------------
    nz_idx = [i for i, x in enumerate(daily) if x > 0]
    n_nz = len(nz_idx)
    first_nz = nz_idx[0] if nz_idx else n
    if n_nz >= 2:
        nz_slope = _plain_slope([math.log1p(daily[i]) for i in nz_idx])
    else:
        nz_slope = 0.0
    m3 = tail3 / min(3, n) if n else 0.0
    if n >= 2 and daily[-2] > 0:
        d2 = daily[-1] / daily[-2]
    else:
        d2 = 2.0 if last > 0 else 0.0
    if n >= 3 and daily[-3] > 0:
        d3 = daily[-2] / daily[-3]
    else:
        d3 = 2.0 if (n >= 3 and daily[-2] > 0) else 0.0
    peak_pos = daily.index(peak) if peak > 0 else -1
    streak = 0
    for x in reversed(daily):
        if x > 0:
            streak += 1
        else:
            break

    # --- creator context ----------------------------------------------
    siblings = creator_ctx.get(game.get("creator"))
    count, cr_h3, cr_t3, cr_max = siblings if siblings else (0, 0.0, 0.0, 0)
    cr_g3_raw = (cr_t3 / cr_h3) if cr_h3 > 0 else 0.0
    if cr_h3 > 0:
        cr_g3 = _clamp(math.log(max(cr_g3_raw, 0.05)), -3.0, 3.0)
    else:
        cr_g3 = 0.0

    feats = [
        reach(last),                                    # 0  pf1
        reach(mean3),                                   # 1  pf3
        reach(mean7),                                   # 2  pf7
        reach(rate3),                                   # 3  pfa3
        reach(rate7),                                   # 4  pfa7
        reach(life_rate),                               # 5  pflife
        proj_g,                                         # 6  proj_g
        math.log1p(last),                               # 7  log_last1
        math.log1p(mean3),                              # 8  log_mean3
        _clamp(last / (total / n), 0, 5) if total > 0 else 0.0,
        # 9  last1_ratio
        math.log(_clamp(tail3 / head3, 0.05, 20.0)) if head3 > 0 else 0.0,
        # 10 lg3
        math.log(_clamp(tail7 / head7, 0.05, 20.0)) if head7 > 0 else 0.0,
        # 11 lg7
        log_slope,                                      # 12 logslope
        accel,                                          # 13 accel
        favshare * 10.0,                                # 14 favshare
        (game.get("avg_session_min") or 0.0) / 10.0,    # 15 session
        math.log1p(days),                               # 16 log_days
        1.0 if 1 <= days <= 4 else 0.0,                 # 17 young
        1.0 if head3 == 0 else 0.0,                     # 18 new_track
        (mean3 / peak) if peak > 0 else 0.0,            # 19 fade
        _clamp(math.log(max(peak / med, 1e-9)), -3, 3) if med > 0 else 0.0,
        # 20 peak_ratio
        slope,                                          # 21 hz_s
        resid_sd,                                       # 22 hz_s_res
        slope_se,                                       # 23 hz_se
        nz_slope,                                       # 24 hz_s_nz
        m3,                                             # 25 m3
        math.log1p(m3),                                 # 26 log_m3
        float(n_nz),                                    # 27 n_nz
        float(first_nz),                                # 28 first_nz
        float(days - n_nz),                             # 29 age_vs_nz
        _clamp(d2, 0, 4),                               # 30 d2
        _clamp(d3, 0, 4),                               # 31 d3
        _clamp(last / max(prev, 1), 0, 5),              # 32 last1_prev
        peak_pos / max(n - 1, 1),                       # 33 peak_pos
        float(n - 1 - peak_pos),                        # 34 peak_age
        float(streak),                                  # 35 streak
        math.log(max(gap, 1)),                          # 36 log_gap
        visits / float(TARGET),                         # 37 visits_frac
        float(count),                                   # 38 cr_n
        cr_g3,                                          # 39 cr_g3
        math.log1p(cr_max) if count else 0.0,           # 40 cr_max_l3
        slope * math.log1p(days),                       # 41 s_x_days
        slope * (1.0 if head3 == 0 else 0.0),           # 42 s_x_new
    ]
    return feats


def _creator_context(games):
    """Aggregate per-creator stats over every game in the snapshot."""
    ctx = {}
    for g in games:
        daily = g.get("daily_visits") or []
        h3 = sum(daily[:3])
        t3 = sum(daily[-3:])
        key = g.get("creator")
        if key in ctx:
            count, sh, st, mx = ctx[key]
            ctx[key] = (count + 1, sh + h3, st + t3, max(mx, t3))
        else:
            ctx[key] = (1, h3, t3, t3)
    return ctx


# ----------------------------------------------------------------------
# Excess growth versus the established pool's drift
# ----------------------------------------------------------------------
def _drift(games):
    """Median day-to-day ratio of established games, one per day step,
    plus the per-step ratio spread (population std)."""
    pool = [g for g in games
            if g.get("visits", 0) >= SMALL
            and len(g.get("daily_visits") or []) >= 14]
    medians = []
    spreads = []
    for t in range(1, 14):
        ratios = [g["daily_visits"][t] / g["daily_visits"][t - 1]
                  for g in pool if g["daily_visits"][t - 1] > 0]
        if ratios:
            medians.append(_median(ratios))
            mu = sum(ratios) / len(ratios)
            var = sum((r - mu) ** 2 for r in ratios) / len(ratios)
            spreads.append(math.sqrt(var) if len(ratios) > 1 else 0.5)
        else:
            medians.append(1.0)
            spreads.append(0.5)
    return medians, spreads


def _excess(daily, drift, spread):
    """Cumulative and late-window excess of a game's daily ratios over
    the platform drift, plus a z-score of the late window."""
    total = 0.0
    late = 0.0
    late_n = 0
    last_t = min(13, len(daily) - 1)
    for t in range(1, last_t + 1):
        if daily[t - 1] <= 0:
            continue
        e = daily[t] / daily[t - 1] - drift[t - 1]
        total += e
        if t >= 11:
            late += e
            late_n += 1
    sd_late = sum(spread[10:13]) / 3.0 if len(spread) >= 13 else 0.5
    z = late / max(sd_late * math.sqrt(max(late_n, 1)), 1e-9)
    return total, late, z


# ----------------------------------------------------------------------
# Hazard: chance the recent trajectory covers the remaining gap
# ----------------------------------------------------------------------
def _crossing_chance(daily, visits, platform_slope):
    n = len(daily)
    recent = sum(daily[-3:]) / min(3, n) if n else 0.0
    if recent <= 0:
        return 0.0
    slope, resid_sd, slope_se = _trend([math.log1p(x) for x in daily[-7:]])
    w_obs = 1.0 / (slope_se ** 2 + 1e-12)
    w_prior = 1.0 / (0.10 ** 2)
    shrunk = (slope * w_obs + platform_slope * w_prior) / (w_obs + w_prior)
    shrunk = _clamp(shrunk, -0.6, 0.6)
    # discounted 30-day projection of the recent daily level
    total = 0.0
    acc = 0.0
    decay = 1.0
    for _ in range(30):
        acc += decay
        decay *= 0.99
        total += recent * math.exp(shrunk * acc)
    spread = math.sqrt(max(resid_sd, 0.05) ** 2 * 8 + 0.25 ** 2)
    gap = TARGET - visits
    return _norm_cdf((math.log(total) - math.log(max(gap, 1.0))) / spread)


# ----------------------------------------------------------------------
# Heuristic track score ("v23"): separate pools for brand-new games
# (no visits in their first three days) and mature ones.
# ----------------------------------------------------------------------
_NEW_W = {"need": 2.0, "last3": 1.0, "favshare": 2.0, "session": 2.0}
_MAT_W = {"growth": 2.0, "need": 2.0, "favshare": 1.0, "session": 1.0,
          "youth": 1.0}


def _faded_spike(daily, tail3):
    if len(daily) < 4:
        return False
    peak = max(daily)
    if peak <= 0:
        return False
    idx = daily.index(peak)
    others = daily[:idx] + daily[idx + 1:]
    return peak > 3.0 * max(_median(others), 1.0) and tail3 < 0.5 * peak


def _isolation(daily):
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


def _track_scores(games):
    pool = []
    for g in games:
        visits = g.get("visits", 0)
        if visits >= SMALL:
            continue
        daily = g.get("daily_visits") or []
        _, head3, tail3, head7, tail7 = _window_stats(daily)
        if _faded_spike(daily, tail3):
            continue
        room = TARGET - visits
        need = ((tail3 / 3.0) * 30.0) / room if (tail3 > 0 and room > 0) else 0.0
        try:
            days = max(1, int(g.get("days_since_release") or 1))
        except (TypeError, ValueError):
            days = 1
        pool.append({
            "id": str(g.get("id")),
            "first3": head3,
            "last3": tail3,
            "growth": (tail7 / head7) if head7 > 0 else 0.0,
            "favshare": (g.get("favorites", 0) / visits) if visits > 0 else 0.0,
            "session": float(g.get("avg_session_min", 0.0)),
            "need": need,
            "youth": -days,
            "isolated": _isolation(daily) > 2.0,
        })
    pct = {}
    for is_new, weights in ((True, _NEW_W), (False, _MAT_W)):
        members = [p for p in pool if (p["first3"] == 0) == is_new]
        if not members:
            continue
        rank_sum = {p["id"]: 0.0 for p in members}
        for column, weight in weights.items():
            order = sorted(members, key=lambda p: (-p[column], p["id"]))
            for pos, p in enumerate(order):
                rank_sum[p["id"]] += weight * pos
        order = sorted(members, key=lambda p: (rank_sum[p["id"]], p["id"]))
        denom = max(len(members) - 1, 1)
        for i, p in enumerate(order):
            pct[p["id"]] = i / denom
    for p in pool:
        if p["isolated"]:
            pct[p["id"]] = min(1.0, pct[p["id"]] + 0.25)
    return {p["id"]: 1.0 - pct[p["id"]] for p in pool}


# ----------------------------------------------------------------------
# Snapshot ranking
# ----------------------------------------------------------------------
def rank_snapshot(games):
    g3, g77 = _platform(games)
    if g3 < GATE_G3 and g77 < GATE_G77:
        return []                       # dead week: no shortlist
    eligible = [g for g in games if g.get("visits", 0) < SMALL]
    if not eligible:
        return []
    plat_slope = math.log(max(g3, 1e-9)) / 11.0 if g3 > 0 else 0.0
    ctx = _creator_context(games)
    drift, spread = _drift(games)
    track = _track_scores(games)

    hazards = []
    logits = []
    track_vals = []
    ids = []
    for g in eligible:
        daily = g.get("daily_visits") or []
        feats = _features(g, ctx)
        exc_cum, exc_l3, exc_z = _excess(daily, drift, spread)
        wide = feats + [exc_cum, exc_l3, exc_z]
        z = BIAS + sum(
            WEIGHTS[j] * (wide[KEPT[j]] - CENTER[j]) / SCALE[j]
            for j in range(len(KEPT)))
        logits.append(z)
        hazards.append(_crossing_chance(daily, g["visits"], plat_slope))
        track_vals.append(track.get(g["id"], -1.0))
        ids.append(g["id"])

    p_haz = _percentile_ranks(hazards)
    p_log = _percentile_ranks(logits)
    p_trk = _percentile_ranks(track_vals)
    scored = [(ids[i], 0.4 * p_haz[i] + 0.5 * p_log[i] + 0.1 * p_trk[i])
              for i in range(len(ids))]
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    if g3 < REGIME_CUTS[0]:
        k = REGIME_SIZES[0]
    elif g3 < REGIME_CUTS[1]:
        k = REGIME_SIZES[1]
    else:
        k = REGIME_SIZES[2]
    return [gid for gid, _ in scored[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
                snapshot = json.load(fh)
            picks = rank_snapshot(snapshot["games"])
        except Exception:
            picks = []
        with open(out_path, "w", encoding="utf-8") as fh:
            for gid in picks:
                fh.write("%s\n" % gid)


if __name__ == "__main__":
    main()
