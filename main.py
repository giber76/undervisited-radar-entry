#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot of Roblox game records and writes a ranked shortlist
of game ids most likely to pass 100,000 total visits within 30 days.

Scoring model: an ensemble of three small gradient-boosted regression trees
(fitted on the 12 public practice snapshots, log of visits 30 days out as
the target) predicts each eligible game's 30-day total; games are ranked by
the implied breakout probability. The list length adapts to the kind of week
the snapshot looks like (platform drift of the established games): viral
weeks get up to 10 picks, normal weeks 6, quiet weeks 3, and a week that
looks like nothing will break out gets an empty list (an empty list scores 1
there, any pick scores 0).

The program is offline, deterministic and stdlib-only. It reads every
`<id>.in` file from MAKEFUN_INPUT_DIR (default /input) and writes the matching
`<id>.out` to MAKEFUN_OUTPUT_DIR (default /output). With two argv paths it
reads one input file and writes one output file; otherwise it reads stdin and
writes stdout (the brief's original interface).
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


def logslope(d, skip_idx=None):
    """Log-linear slope of daily visits (per day), ignoring zero days."""
    xs = []
    ys = []
    for i, v in enumerate(d):
        if v > 0 and i != skip_idx:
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


def features(g):
    """The 23 features the fitted model was trained on, in order."""
    d = list(g.get("daily_visits") or [])
    d = d[-14:]  # the spec gives exactly 14 days; keep only the most recent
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
    prev3_slice = d[-6:-3] if n >= 4 else []
    prev3 = sum(prev3_slice) / 3.0 if prev3_slice else first7
    med = sorted(d)[n // 2]
    mxd = max(d)
    imax = d.index(mxd)
    spike_share = mxd / max(float(sum(d)), 1.0)
    skip = imax if mxd > 3 * max(med, 1) else None
    s = logslope(d)
    s_rob = logslope(d, skip)
    s5 = logslope(d[-5:])
    s7 = logslope(d[-7:])
    nz = sum(1 for v in d if v > 0)
    first_nz = next((v for v in d if v > 0), 0)
    need = (100000.0 - visits) / 30.0

    def proj(slope, horizon):
        if slope <= 0:
            return visits + 30.0 * max(last3, 1.0)
        tot = 0.0
        cur = last3
        for t in range(30):
            cur *= math.exp(slope) if t < horizon else 1.0
            tot += cur
        return visits + tot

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
        "spike_share": spike_share,
        "post_spike": last3 / max(float(mxd), 1.0),
        "days_since_spike": (n - 1) - imax,
        "peak_hold": d[-1] / max(float(mxd), 1.0),
        "rec": math.log((last3 + 1.0) / (prev3 + 1.0)),
        "log_proj": math.log(proj(s_rob, 10) / 100000.0),
        "grow_ratio": last7 / max(first7, 1.0),
        "nz": nz,
        "log_first_nz": math.log(first_nz + 1.0),
        "mom37": math.log((last3 + 1.0) / (last7 + 1.0)),
        "slope_x_fav": s_rob * fav * 100.0,
        "slope_x_sess": s_rob * sess,
    }


def bin_index(edges, value):
    """searchsorted: first edge index with edges[i] >= value, else len(edges)."""
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if edges[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


def tree_apply(node, xbins):
    while isinstance(node, list):
        f, b, left, right = node
        node = left if xbins[f] <= b else right
    return node


def predict_log_total(feat):
    """Mean predicted log 30-day visits over the three ensembles."""
    x = [feat[name] for name in FEATURES]
    total = 0.0
    for model in MODELS:
        xbins = [bin_index(model["edges"][j], x[j]) for j in range(len(x))]
        pred = float(model["base"])
        for tree in model["trees"]:
            pred += LR * tree_apply(tree, xbins)
        total += pred
    return total / len(MODELS)


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    eligible = [g for g in games if float(g.get("visits") or 0) < 25000]

    # Platform drift from the established games (>= 25k visits): the kind of
    # week shows in their daily visits.
    big = [g for g in games if float(g.get("visits") or 0) >= 25000]
    if big:
        slopes = sorted(
            logslope(list(g.get("daily_visits") or [0])[-14:]) for g in big
        )
        big_med = slopes[len(slopes) // 2]
        last3_tot = sum(
            sum(list(g.get("daily_visits") or [0])[-3:]) for g in big
        )
        first3_tot = sum(
            sum(list(g.get("daily_visits") or [0])[:3]) for g in big
        )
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
        feat = features(g)
        pred = predict_log_total(feat)
        prob = norm_cdf((pred - LOG100K) / SIGMA)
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
