#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot of Roblox game records and writes a ranked shortlist
of the eligible games (under 25,000 total visits) most likely to pass
100,000 total visits within the 30 days after the snapshot, likeliest first.

Method: an ensemble of three small gradient-boosted regression-tree models
(depth 4, 100 trees each, learning rate 0.1, minimum leaf 40, seeds 0-2),
fitted on the kit's 12 public practice snapshots, predicts each game's log
visits 30 days out from 23 features (spike-robust growth slopes, recent
level against the daily rate needed to reach 100k, favorites and session
quality, spike shape, momentum, a 30-day projection, new-launch markers).
The predicted total becomes a breakout probability through the residual
spread of the fit. How many games to list adapts to the kind of week the
snapshot looks like, read off the established games' drift: viral weeks get
up to 10 picks, normal weeks 6, quiet weeks 3, and a week that looks like
nothing will break out gets an empty list (an empty list scores 1 there,
any pick scores 0).

Offline, deterministic, Python 3 standard library only. File mode reads
every `<id>.in` from MAKEFUN_INPUT_DIR (default /input) and writes the
matching `<id>.out` to MAKEFUN_OUTPUT_DIR (default /output), which is how
the grader runs it. With two argv paths it reads one input file and writes
one output file; otherwise it reads stdin and writes stdout.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOG100K = math.log(100000.0)

# Fitted weights (see weights.json): three gradient-boosted tree ensembles
# trained on the kit's 12 practice snapshots (2,325 eligible games).
with open(os.path.join(HERE, "weights.json"), "r", encoding="utf-8") as fh:
    WEIGHTS = json.load(fh)

FEATURES = WEIGHTS["features"]
LR = float(WEIGHTS["lr"])
SIGMA = float(WEIGHTS["sigma"])
MODELS = WEIGHTS["models"]


def _logslope(d, skip=None):
    """Log-linear slope of daily visits per day, ignoring zero days."""
    xs = []
    ys = []
    for i, v in enumerate(d):
        if v > 0 and i != skip:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _project(visits, last3, slope, horizon=10):
    """Projected visits 30 days out under a growth slope that holds for
    `horizon` days and then flattens."""
    if slope <= 0:
        return visits + 30.0 * max(last3, 1.0)
    total = 0.0
    cur = last3
    for t in range(30):
        if t < horizon:
            cur *= math.exp(slope)
        total += cur
    return visits + total


def game_features(g):
    """The 23 features the fitted model was trained on, in order."""
    d = list(g.get("daily_visits") or [])[-14:]
    n = len(d)
    if n == 0:
        d = [0]
        n = 1
    visits = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0) / max(visits, 1.0)
    sess = float(g.get("avg_session_min") or 0)
    age = int(g.get("days_since_release") or 1)

    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 4 else first7
    med = sorted(d)[n // 2]
    mxd = max(d)
    imax = d.index(mxd)
    spike = imax if mxd > 3 * max(med, 1) else None

    s = _logslope(d)
    s_rob = _logslope(d, spike)
    s5 = _logslope(d[-5:])
    s7 = _logslope(d[-7:])
    nz = sum(1 for v in d if v > 0)
    first_nz = next((v for v in d if v > 0), 0)
    need = (100000.0 - visits) / 30.0

    return {
        "slope": s,
        "slope_rob": s_rob,
        "slope5": s5,
        "slope7": s7,
        "log_last3": math.log(last3 + 1.0),
        "log_last": math.log(d[-1] + 1.0),
        "cov": math.log((last3 + 1.0) / need) if need > 0 else math.log(last3 + 1.0),
        "fav": fav,
        "sess": sess,
        "log_age": math.log(max(age, 1)),
        "log_visits": math.log(visits + 1.0),
        "spike_share": mxd / max(float(sum(d)), 1.0),
        "post_spike": last3 / max(float(mxd), 1.0),
        "days_since_spike": (n - 1) - imax,
        "peak_hold": d[-1] / max(float(mxd), 1.0),
        "rec": math.log((last3 + 1.0) / (prev3 + 1.0)),
        "log_proj": math.log(_project(visits, last3, s_rob) / 100000.0),
        "grow_ratio": last7 / max(first7, 1.0),
        "nz": nz,
        "log_first_nz": math.log(first_nz + 1.0),
        "mom37": math.log((last3 + 1.0) / (last7 + 1.0)),
        "slope_x_fav": s_rob * fav * 100.0,
        "slope_x_sess": s_rob * sess,
    }


def _bin_index(edges, value):
    """First edge index with edges[i] >= value, else len(edges)."""
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if edges[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _tree_value(node, xbins):
    while isinstance(node, list):
        f, b, left, right = node
        node = left if xbins[f] <= b else right
    return node


def predict_log_total(feat):
    """Mean predicted log 30-day visits over the three ensembles."""
    x = [feat[name] for name in FEATURES]
    total = 0.0
    for model in MODELS:
        xbins = [_bin_index(model["edges"][j], x[j]) for j in range(len(x))]
        pred = float(model["base"])
        for tree in model["trees"]:
            pred += LR * _tree_value(tree, xbins)
        total += pred
    return total / len(MODELS)


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _fade_factor(d):
    """Discount for a game already fading at the snapshot: its final day
    collapsed far below its recent average, or its last 3 days run well
    below the 3 days before them, while the 14-day slope is still
    positive. Such a game peaked and is declining — the p01 held-out
    miss (a 3-day-old game already falling at the snapshot). Returns a
    factor in [0.5, 1.0]; 1.0 when the game shows no fade."""
    n = len(d)
    if n < 6:
        return 1.0
    last3 = sum(d[-3:]) / 3.0
    prev3 = sum(d[-6:-3]) / 3.0
    last1 = d[-1]
    factor = 1.0
    if last3 > 0 and last1 < 0.5 * last3:
        factor = min(factor, 0.5)  # cliff drop on the final day
    if prev3 > 0 and last3 < 0.8 * prev3:
        factor = min(factor, 0.75)  # sustained 3-day decline
    return factor


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    eligible = [g for g in games if float(g.get("visits") or 0) < 25000]

    # Platform drift from the established games (>= 25k visits): the kind of
    # week shows in their daily visits.
    big = [g for g in games if float(g.get("visits") or 0) >= 25000]
    if big:
        slopes = sorted(_logslope(list(g.get("daily_visits") or [0])[-14:]) for g in big)
        big_med = slopes[len(slopes) // 2]
        last3_tot = sum(sum(list(g.get("daily_visits") or [0])[-3:]) for g in big)
        first3_tot = sum(sum(list(g.get("daily_visits") or [0])[:3]) for g in big)
        big_ratio = last3_tot / max(float(first3_tot), 1.0)
    else:
        big_med, big_ratio = 0.0, 1.0

    if big_med < -0.018 or big_ratio < 0.92:
        return []  # a week where nothing breaks out: empty list scores 1
    if big_med > 0.015:
        limit = 10  # viral week: more than 10 breakouts, fill the list
    elif big_med > -0.005:
        limit = 6  # normal week
    else:
        limit = 3  # quiet week: only 2-4 breakouts, short lists win

    scored = []
    for g in eligible:
        feat = game_features(g)
        pred = predict_log_total(feat)
        prob = _norm_cdf((pred - LOG100K) / SIGMA)
        # A game already fading at the snapshot is less likely to break
        # out than its 14-day slope suggests; discount it before ranking.
        prob *= _fade_factor(list(g.get("daily_visits") or [])[-14:])
        scored.append((prob, str(g["id"])))
    # Highest probability first; id breaks ties so output is deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:limit]]


def process(text):
    snapshot = json.loads(text)
    return json.dumps({"ranked": rank_snapshot(snapshot)})


def main(argv):
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isdir(input_dir):
        os.makedirs(output_dir, exist_ok=True)
        for name in sorted(os.listdir(input_dir)):
            if not name.endswith(".in"):
                continue
            with open(os.path.join(input_dir, name), "r", encoding="utf-8") as fh:
                text = fh.read()
            out = process(text)
            with open(
                os.path.join(output_dir, name[: -len(".in")] + ".out"),
                "w",
                encoding="utf-8",
            ) as fh:
                fh.write(out + "\n")
        return 0
    if len(argv) >= 3:
        with open(argv[1], "r", encoding="utf-8") as fh:
            text = fh.read()
        with open(argv[2], "w", encoding="utf-8") as fh:
            fh.write(process(text) + "\n")
        return 0
    sys.stdout.write(process(sys.stdin.read()) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
