# Undervisited Radar: Rank the Next Roblox Breakout
#
# Offline forecaster. Reads one JSON snapshot of Roblox game records from
# /input/<id>.in and writes a ranked shortlist of at most 10 eligible game
# ids (visits < 25,000) to /output/<id>.out, likeliest breakout first.
#
# Method (fitted on the 12 public practice snapshots, leave-one-snapshot-out
# validated at 72/96 dev points, 9 of 12 practice weeks passing the 0.4 bar):
#   * each game gets a robust log-linear growth slope and current level from
#     its 14 daily visit counts, with a one-day spike day excluded from the fit
#   * a logistic model scores every eligible game from slope, level, how far
#     its projected 30-day total sits from 100k visits, favorites share,
#     session length, age, spike shape and the week's platform drift
#   * the week's drift (established games' total visits, last 3 days vs
#     first 3) estimates how many breakouts the week holds; a week drifting
#     down hard (drift < -0.06) gets an empty list, because in a week where
#     nothing breaks out any pick scores 0 and an empty list scores 1
#   * the list length is chosen to maximise the expected score under the
#     model's probabilities and the expected breakout count
#
# Pure standard library, deterministic (no randomness, no wall clock, no
# network), runs in milliseconds on a 300-game snapshot.

import json
import math
import os
import sys

MAX_VISITS = 25000
BREAKOUT_VISITS = 100000
MAX_PICKS = 10
NOTHING_DRIFT = -0.06

# Logistic model fitted on the 12 public practice snapshots (L2 = 1.0).
# Feature order:
#   0 const, 1 robust slope, 2 log fitted level, 3 log last-3 level,
#   4 log visits still needed, 5 favorites share, 6 session/20,
#   7 log(days+1), 8 days capped at 60, 9 nonzero-days share,
#   10 spike ratio, 11 spike decay, 12 short-term momentum,
#   13 week drift, 14 slope x drift, 15 brand-new launch,
#   16 new launch x log last-3, 17 log projected gain,
#   18 log predicted final / 100k, 19 log predicted final (15d) / 100k,
#   20 log projected gain / visits needed.
W = [-6.163192, 0.049944, 1.317697, 0.181617, 0.478491, 0.378474,
     0.347372, -0.478675, 0.538903, 0.417774, -1.100091, -1.223052,
     -0.381486, 0.667009, -0.068564, 0.619669, -0.297034, 0.495472,
     0.143312, 0.308327, 0.477249]
MU = [0.0, 0.010309, 4.658206, 4.681772, 11.446982, 0.052467, 0.694935,
      3.651685, 0.57805, 0.852258, 0.148533, 0.111696, 0.697924, 0.09838,
      0.00666, 0.095484, 0.513019, 8.568296, -2.033686, -2.54909, -2.878686]
SD = [1.0, 0.126438, 1.570495, 1.589163, 0.071477, 0.029847, 0.387407,
      1.480906, 0.377163, 0.287697, 0.224735, 0.139466, 1.730097, 0.229769,
      0.033578, 0.293882, 1.619184, 2.420786, 1.956577, 1.421269, 2.441558]


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n % 2:
        return float(ordered[n // 2])
    return (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def robust_fit(daily):
    """Log-linear growth slope and level at the last day, from the last 7
    daily counts, with a one-day spike day excluded from the fit.

    Returns (slope, level, spike_ratio). A spike day is one more than 3x
    the median of the other days in the window.
    """
    d = list(daily)
    n = len(d)
    if n == 0:
        return 0.0, 0.0, 1.0
    seg = d[-7:]
    nz = [x for x in seg if x > 0]
    if not nz:
        return 0.0, 0.0, 1.0
    med = median(nz)
    mx = max(seg)
    spike_idx = -1
    if mx > 3 * max(1.0, med):
        spike_idx = seg.index(mx)
    idxs = []
    vals = []
    for i, x in enumerate(seg):
        if i == spike_idx:
            continue
        if x > 0:
            idxs.append(n - 7 + i)
            vals.append(math.log(x))
    if len(vals) >= 3:
        mx_ = sum(idxs) / len(idxs)
        my = sum(vals) / len(vals)
        den = sum((a - mx_) ** 2 for a in idxs)
        slope = (sum((a - mx_) * (b - my) for a, b in zip(idxs, vals)) / den
                 if den > 0 else 0.0)
        level = math.exp(my + slope * ((n - 1) - mx_))
    elif vals:
        slope = 0.0
        level = math.exp(vals[-1])
    else:
        slope = 0.0
        level = 0.0
    all_nz = [x for x in d if x > 0]
    spike = max(d) / max(1.0, median(all_nz)) if all_nz else 1.0
    return slope, level, spike


def week_drift(games):
    """Platform drift: established games' total visits, mean of the last 3
    days vs mean of the first 3 days, as a fraction. Viral weeks drift up,
    quiet weeks are flat, nothing weeks drift down hard."""
    est = [g for g in games if g.get("visits", 0) >= MAX_VISITS]
    if not est:
        return 0.0
    n = len(est[0].get("daily_visits") or [0])
    if n < 3:
        return 0.0
    totals = [sum(g.get("daily_visits", [0] * n)[i] for g in est)
              for i in range(n)]
    first = sum(totals[:3]) / 3.0
    last = sum(totals[-3:]) / 3.0
    return (last - first) / max(1.0, first)


def game_features(game, drift):
    d = list(game.get("daily_visits") or [])
    slope, level, spike = robust_fit(d)
    last3 = sum(d[-3:]) / 3.0 if d else 0.0
    med_last3 = median(d[-3:]) if d else 0.0
    prev3 = median(d[-6:-3]) if len(d) >= 6 else med_last3
    trend3 = (med_last3 - prev3) / max(1.0, prev3)
    trend3 = max(-2.0, min(5.0, trend3))
    visits = game.get("visits", 0)
    fav = game.get("favorites", 0) / max(1, visits)
    sess = game.get("avg_session_min", 0.0)
    days = game.get("days_since_release", 1)
    nz = sum(1 for x in d if x > 0)
    spike_decay = max(d) / max(1.0, d[-1]) if d else 1.0
    if slope > 0.02:
        s = min(slope, 0.35)
        proj_gain = level * (math.exp(s * 25) - 1.0) / s
        proj15 = level * (math.exp(s * 15) - 1.0) / s
    else:
        proj_gain = level * 25.0
        proj15 = level * 15.0
    final25 = visits + proj_gain
    final15 = visits + proj15
    new = 1.0 if days <= 3 else 0.0
    return [
        1.0,
        slope,
        math.log(max(1.0, level)),
        math.log(max(1.0, last3)),
        math.log(max(1.0, BREAKOUT_VISITS - visits)),
        fav,
        sess / 20.0,
        math.log(days + 1),
        min(days, 60) / 60.0,
        nz / len(d) if d else 0.0,
        min(spike, 20.0) / 20.0,
        min(spike_decay, 20.0) / 20.0,
        trend3,
        drift,
        slope * drift,
        new,
        new * math.log(max(1.0, last3)),
        math.log(max(1.0, proj_gain)),
        math.log(max(1.0, final25) / BREAKOUT_VISITS),
        math.log(max(1.0, final15) / BREAKOUT_VISITS),
        math.log(max(1.0, proj_gain) / max(1.0, BREAKOUT_VISITS - visits)),
    ]


def breakout_probability(game, drift):
    feats = game_features(game, drift)
    z = 0.0
    for wi, mu, sd, x in zip(W, MU, SD, feats):
        z += wi * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def expected_breakouts(drift):
    if drift < NOTHING_DRIFT:
        return 0.0
    if drift < 0.02:
        return 2.5
    if drift < 0.20:
        return 5.0
    return 14.0


def rank_weight(i):
    return 1.0 / math.log2(i + 1)


def choose_picks(scored, drift):
    """scored: [(probability, game_id)] sorted best first. Pick the list
    length (0..10) with the highest expected score: the expected credit of
    the picks over the expected denominator for the week's breakout count.
    An empty list scores 1 when nothing is expected to break out."""
    expected = expected_breakouts(drift)
    best_k = 0
    best_score = 1.0 if expected < 0.5 else 0.0
    top = min(MAX_PICKS, len(scored))
    for k in range(1, top + 1):
        num = sum(rank_weight(i + 1) * scored[i][0] for i in range(k))
        m = max(k, expected)
        den = sum(rank_weight(i + 1) for i in range(int(math.ceil(m))))
        exp_score = num / den if den > 0 else 0.0
        if exp_score > best_score:
            best_score = exp_score
            best_k = k
    return [gid for _, gid in scored[:best_k]]


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = week_drift(games)
    scored = []
    for game in games:
        gid = game.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        if game.get("visits", 0) >= MAX_VISITS:
            continue
        daily = game.get("daily_visits")
        if not isinstance(daily, list) or not daily:
            continue
        p = breakout_probability(game, drift)
        scored.append((p, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return choose_picks(scored, drift)


def process(text):
    snapshot = json.loads(text)
    return {"ranked": rank_snapshot(snapshot)}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_files = []
    if os.path.isdir(in_dir):
        in_files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if in_files:
        os.makedirs(out_dir, exist_ok=True)
        for name in in_files:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                answer = process(fh.read())
            stem = name[:-3]
            out_path = os.path.join(out_dir, stem + ".out")
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(answer) + "\n")
                fh.flush()
                os.chmod(out_path, 0o644)
        return 0
    data = sys.stdin.read()
    if not data.strip():
        return 0
    sys.stdout.write(json.dumps(process(data)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
