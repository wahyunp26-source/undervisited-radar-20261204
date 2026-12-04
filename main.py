#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one JSON snapshot of game records and writes a ranked shortlist of at
most 10 game ids, likeliest breakout first. Only games with under 25,000
total visits and released at most 60 days ago are eligible.

Method (fitted on the 12 public practice snapshots):
  * spike-clean each game's 14 daily visit counts (any single day above 3x
    the median of the nonzero days is replaced by that median), then fit a
    log-linear trend: per-day growth rate and fitted level at the last day.
  * project the next 30 days exponentially from that trend and compare the
    projection with the 100,000-visit bar; combine with favorites share,
    average session length, week-over-week momentum and acceleration into a
    16-feature logistic model of breakout probability.
  * classify the week from platform drift: the median week-over-week visit
    ratio of the established games (25k+ visits). Drift below 0.895 means a
    week where nothing breaks out, so the answer is the empty list.
  * list length is capped by week type, because the score dilutes extra
    picks once the list is longer than the number of breakouts: quiet weeks
    (drift < 1.00) list at most 3, normal weeks (drift < 1.12) at most 6,
    viral weeks at most 10. Only games with probability >= 0.12 are listed.

Pure standard library, no network, deterministic: the same snapshot always
produces the same bytes.

I/O protocol: the grader hands the case through the MAKEFUN_INPUT_DIR and
MAKEFUN_OUTPUT_DIR environment variables (one .in file in the input dir,
answer written as <same stem>.out in the output dir). If those are absent,
/input and /output are tried; if those are absent too, the snapshot is read
from stdin when stdin is non-empty and the answer goes to stdout.
"""

import json
import math
import os
import statistics
import sys

# Logistic model fitted on the 12 public practice snapshots (mini-batch
# gradient descent, L2 0.3, positive-class weight 8). Feature order:
#   0 growth (per-day log slope, spike-cleaned)
#   1 log fitted level at the last day
#   2 log10 projected total visits at +30 days over 100,000
#   3 favorites share (favorites / visits)
#   4 average session length in minutes
#   5 log10 total visits
#   6 log days since release
#   7 log second-half / first-half daily visits
#   8 last day's visits over the mean daily visits
#   9 acceleration (second-half slope minus first-half slope)
#  10 residual std of the log-linear fit
#  11 coverage (nonzero days over days since release, capped at 14)
#  12 platform drift (same for every game in the snapshot)
#  13 growth * log fitted level
#  14 fraction of days replaced by spike cleaning
#  15 log10 days at the current level needed to close the gap to 100k
MU = [0.17721140716000042, 4.993286607141216, 0.768571506205316,
      0.053088120086894, 13.903774879890184, 3.4110955114086066,
      2.57275908546779, 1.9970638657597966, 2.317167483659836,
      0.12311823040603184, 0.7338339771548145, 1.0, 1.006844116809641,
      1.0152180035915315, 0.015981959015589763, 2.8185640935109753]
SD = [0.23438576820460177, 1.6307305417447895, 2.711425551299197,
      0.030510763756669772, 7.799442513829716, 0.5858908709761997,
      1.0412906103789974, 3.0635911539297354, 2.810237875100108,
      0.6565311100443751, 0.7172609502781422, 1.0, 0.14037316566715252,
      1.5848022987088592, 0.0549746236630131, 0.7415118577476034]
W = [1.1388449144259136, 1.5684385521804598, -0.5299007749427498,
     0.4835712263501788, 0.34032451875358466, -0.2610382993565098,
     1.078003924485383, 0.7749324064510962, 2.124177123901521,
     0.31901090155525724, -0.08375563208591154, 0.0, 1.142525261154875,
     -1.5440755192793647, 0.4542754536912103, -1.3863280457564837]
B0 = -2.9135739644831755

THRESHOLD = 0.12
DRIFT_CUT = 0.895
MAX_VISITS = 25000
MAX_AGE_DAYS = 60
# List caps by week type: (drift below 1.00, drift below 1.12, else).
CAPS = (3, 6, 10)


def _median(values):
    return statistics.median(values) if values else 0.0


def _linfit(xs, ys):
    """Least-squares line y ~ a + b*x; returns (a, b)."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx if sxx else 0.0
    return my - b * mx, b


def _spike_clean(daily):
    """Replace any single-day count above 3x the nonzero median with it."""
    nonzero = [c for c in daily if c > 0]
    med = _median(nonzero)
    if med <= 0:
        return list(daily), 0
    cleaned = []
    replaced = 0
    for c in daily:
        if c > 3 * med:
            cleaned.append(med)
            replaced += 1
        else:
            cleaned.append(c)
    return cleaned, replaced


def platform_drift(games):
    """Median week-over-week visit ratio of established games (25k+ visits).

    Established games carry the platform's own drift: in a viral week the
    whole platform rises, in a nothing week it falls. Games with fewer than
    14 daily counts cannot give a week-over-week ratio and are skipped; if
    no established game qualifies, the week is treated as neutral (1.0).
    """
    ratios = []
    for g in games:
        if g.get("visits", 0) < MAX_VISITS:
            continue
        daily = g.get("daily_visits") or []
        if len(daily) < 14:
            continue
        first = sum(daily[:7])
        second = sum(daily[7:])
        if first > 0:
            ratios.append(second / first)
    return _median(ratios) if ratios else 1.0


def game_features(game, drift):
    """The 16 model features for one game, in the fitted order."""
    daily = game.get("daily_visits") or []
    n = len(daily)
    cleaned, replaced = _spike_clean(daily)
    xs = list(range(n))
    ys = [math.log(v + 1.0) for v in cleaned]
    a, b = _linfit(xs, ys)
    # Fitted daily level at the most recent day (guard the exponent).
    exponent = a + b * (n - 1)
    if exponent > 700.0:
        exponent = 700.0
    level = math.exp(exponent) - 1.0
    # Exponential projection of the next 30 days of visits.
    if abs(b) < 1e-9:
        proj30 = 30.0 * max(level, 0.0)
    elif b > 0:
        proj30 = (max(level, 0.0) * math.exp(b)
                  * (math.exp(30 * b) - 1.0) / (math.exp(b) - 1.0))
    else:
        proj30 = (max(level, 0.0) * math.exp(b)
                  * (1.0 - math.exp(30 * b)) / (1.0 - math.exp(b)))
    visits = game.get("visits", 0)
    gap = max(100000 - visits, 1)
    fav_share = game.get("favorites", 0) / max(visits, 1)
    session = game.get("avg_session_min", 0.0) or 0.0
    age = game.get("days_since_release", 1) or 1
    half = n // 2
    first = sum(cleaned[:half])
    second = sum(cleaned[half:])
    w2w = math.log((second + 1.0) / (first + 1.0))
    mean_daily = sum(cleaned) / max(n, 1)
    last_share = cleaned[-1] / max(mean_daily, 1.0) if n else 0.0
    _, b_first = _linfit(list(range(7)),
                         [math.log(v + 1.0) for v in cleaned[:7]])
    _, b_second = _linfit(list(range(7)),
                          [math.log(v + 1.0) for v in cleaned[7:]])
    accel = b_second - b_first
    residuals = [y - (a + b * x) for x, y in zip(xs, ys)]
    rstd = statistics.pstdev(residuals) if len(residuals) > 1 else 0.0
    nonzero_days = sum(1 for v in cleaned if v > 0)
    cover = nonzero_days / max(min(age, n), 1)
    logproj = math.log10((visits + max(proj30, 0.0)) / 100000.0)
    need = math.log10(gap / max(level, 1.0))
    return [b, math.log(level + 1.0), logproj, fav_share, session,
            math.log10(visits + 1.0), math.log(age), w2w, last_share,
            accel, rstd, cover, drift, b * math.log(level + 1.0),
            replaced / max(n, 1), need]


def breakout_prob(feats):
    """Logistic probability from the fitted weights (features standardized)."""
    z = B0
    for j in range(len(W)):
        f = feats[j]
        # Clamp far-out-of-training-range values so a freak snapshot can
        # never produce inf or nan; inside the training range this is inert.
        lo = MU[j] - 8.0 * SD[j]
        hi = MU[j] + 8.0 * SD[j]
        if f < lo:
            f = lo
        elif f > hi:
            f = hi
        z += W[j] * (f - MU[j]) / SD[j]
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < DRIFT_CUT:
        # A week where nothing breaks out: the empty list is the only
        # answer that scores.
        return []
    if drift < 1.0:
        cap = CAPS[0]
    elif drift < 1.12:
        cap = CAPS[1]
    else:
        cap = CAPS[2]
    scored = []
    for game in games:
        visits = game.get("visits", 0)
        if visits >= MAX_VISITS:
            continue
        age = game.get("days_since_release", 1) or 1
        if age > MAX_AGE_DAYS:
            continue
        p = breakout_prob(game_features(game, drift))
        if p >= THRESHOLD:
            scored.append((p, game.get("id")))
    # Strongest first; the id breaks ties so the order is fully fixed.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:cap]]


def _read_input_file(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _find_case_file(directory):
    """The single .in file in a directory (first by name if several)."""
    names = sorted(fn for fn in os.listdir(directory) if fn.endswith(".in"))
    if not names:
        return None
    return os.path.join(directory, names[0])


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    snapshot = None
    out_path = None
    if in_dir and out_dir:
        if os.path.isfile(in_dir):
            case_path = in_dir
        else:
            case_path = _find_case_file(in_dir)
        if case_path is None:
            raise SystemExit("no .in case file in MAKEFUN_INPUT_DIR")
        snapshot = _read_input_file(case_path)
        stem = os.path.basename(case_path)
        if stem.endswith(".in"):
            stem = stem[:-3]
        out_path = os.path.join(out_dir, stem + ".out")
    elif os.path.isdir("/input") and os.path.isdir("/output"):
        case_path = _find_case_file("/input")
        if case_path is None:
            raise SystemExit("no .in case file in /input")
        snapshot = _read_input_file(case_path)
        stem = os.path.basename(case_path)
        if stem.endswith(".in"):
            stem = stem[:-3]
        out_path = os.path.join("/output", stem + ".out")
    else:
        raw = sys.stdin.read()
        if not raw.strip():
            raise SystemExit("no snapshot on stdin and no input directory")
        snapshot = json.loads(raw)
    ranked = rank_snapshot(snapshot)
    answer = json.dumps({"ranked": ranked})
    if out_path is not None:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(answer + "\n")
    else:
        sys.stdout.write(answer + "\n")


if __name__ == "__main__":
    main()
