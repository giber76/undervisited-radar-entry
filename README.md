# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500, free to enter).

## What it does

`main.py` reads one JSON snapshot of Roblox game records and writes a ranked
shortlist (at most 10 game ids) of the games under 25,000 total visits most
likely to pass 100,000 visits within the following 30 days, likeliest first.

## How it works

1. **Per-game features (23).** From each game's 14 days of daily visits:
   log-linear growth slope (whole window, last 7 days, last 5 days, and a
   spike-robust slope that drops a single-day outlier), recent level
   (last-3-day mean vs the daily rate needed to reach 100k), favorites/visit
   ratio, average session length, age, spike shape (spike share of 14-day
   volume, post-spike level, days since the spike, peak hold), momentum
   (last-3 vs prior-3, last-3 vs last-7), a 30-day projection under the
   robust slope, and new-launch markers (days with activity, first active
   day's volume). The spike handling matters: a one-day spike that fades
   within days looks like explosive growth to a naive slope but is a
   different animal from sustained growth.
2. **Model.** An ensemble of three gradient-boosted regression-tree models
   (depth 4, 100 trees each, learning rate 0.1, min leaf 40, seeds 0–2, each
   tree fitted on a deterministic 90% row subsample), fitted on the kit's 12
   public practice snapshots (2,325 eligible games), predicting log visits
   30 days out. The predicted total is turned into a breakout probability
   with the out-of-fold residual spread (σ = 0.447). Fitted weights live in
   `weights.json` (bin edges + trees, full precision).
3. **Week-kind list length.** The platform's drift is read off the
   established games (≥ 25k visits): their median daily-visits slope and
   last-3 vs first-3 total ratio. A week that looks like nothing breaks out
   (median slope < −0.018 or ratio < 0.92) gets an **empty list** — an empty
   list scores 1 there, any pick scores 0. Otherwise the list length adapts
   to the expected number of breakouts: viral weeks 10 picks, normal weeks 6,
   quiet weeks 3 (in a quiet week only 2–4 games break out, and a long list
   dilutes the rank-discounted score).

## Validation (leave-one-snapshot-out, honest estimate)

Fitting on 11 practice snapshots and testing on the held-out 12th, over all
12 folds, scored with the kit's own formula at the 0.4 bar:

| model | mean score | cases passed @0.4 |
|---|---|---|
| logistic regression on the same features | 0.55 | 6/12 |
| ridge regression on log 30-day visits | 0.65 | 9/12 |
| **GBM ensemble (this entry)** | **0.72** | **11/12** |

Per-case held-out scores: p01 0.23, p02 0.41, p03 0.77, p04 0.62, p05 0.62,
p06 0.66, p07 0.71, p08 0.85, p09 0.75, p10–p12 1.00 (empty lists, correct).
The only held-out miss is p01, whose second breakout is a 3-day-old game
whose daily visits were already declining at the snapshot — close to
unpredictable by the rules' own admission (some games start rising only
after the snapshot, which nothing in it shows).

The submitted model is the same ensemble re-fitted on all 12 practice
snapshots. On the kit's dev examples it scores 100/100 points (13/13 pass);
note p01–p12 are in-sample there, so the honest number is the 0.72 / 11-of-12
above. The brief's own example (ex1) is a genuine holdout and passes with
score 1.0.

## Running it

Offline, deterministic, Python 3 stdlib only, ~0.1 s per snapshot (cap 2 s).

```sh
# file mode (how the grader runs it)
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
# single files
python3 main.py snapshot.in answer.out
# stdin / stdout (the brief's original interface)
python3 main.py < snapshot.in
```

Output is `{"ranked": ["g123", ...]}` — at most 10 ids, all eligible games in
the snapshot, likeliest first; `{"ranked": []}` on a week where nothing is
expected to break out.

## Files

- `main.py` — the entry (Python 3.13, stdlib only)
- `weights.json` — fitted GBM weights (bin edges + trees)
- `LICENSE` — MIT
- `.makefun/owner.json` — account claim file
