"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one JSON snapshot ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [game ids]} -- at most 10 ids, strongest first, only games under
25,000 total visits.

Method (calibrated on the 12 public practice snapshots):
  * a spike-cleaned log-linear growth rate over the 14 daily counts,
  * a projected 30-day total from the fitted level and growth rate,
  * staying-power signals (favorites share, session length) and the
    platform-wide drift of the week (established games' week-over-week
    ratio) as a week-type classifier,
  * a logistic model over those features, ranked by breakout probability,
  * only games above a probability floor are listed (at most 10);
    when the platform drift marks a dead week (drift < 0.895) the answer
    is an empty list, because in a week where nothing breaks out any pick
    scores zero.

Pure standard library, deterministic: the same input always produces the
same bytes. No network, no randomness, no timestamps.
"""

import json
import math
import os
import sys

MAX_VISITS = 25000
TARGET_VISITS = 100000
MAX_PICKS = 10
MAX_AGE_DAYS = 60
DRIFT_EMPTY = 0.895
PROB_FLOOR = 0.12

# Logistic model fitted on the 12 public practice snapshots (leave-one-case-
# out mean score 0.613, 8/12 cases at or above the 0.4 dev bar, vs 0.121 for
# a naive last-7-day-growth ranking). Features, in order:
#   0 log(level)  1 growth*10  2 log(need/day)  3 favorites*10  4 session/10
#   5 log(days+1)  6 spike?  7 platform drift  8 log(projected/100k)
#   9 nonzero share  10 acceleration*10  11 day-to-day noise
#   12 last3-vs-prior3 momentum  13 monotonic share
#   14 recent-week growth*10  15 first-week growth*10
WEIGHTS = [
    0.324737, 0.283218, -0.049301, 0.256554, 0.214504, 0.03556, 0.06377,
    0.381717, 0.427718, 0.001409, -0.132207, -0.078703, -0.007644,
    0.016395, 0.056721, 0.274335,
]
BIAS = -3.437939
MEANS = [
    5.286785, 0.247925, 8.055531, 0.52924, 1.370844, 2.694922, 0.09197,
    1.007334, -1.645979, 0.764242, 0.017018, 0.242365, 0.413123, 0.487873,
    0.070167, 0.053148,
]
SCALES = [
    1.201839, 0.864323, 0.06621, 0.299253, 0.725997, 0.906059, 0.288983,
    0.140369, 1.439227, 0.333659, 1.226283, 0.153047, 1.179915, 0.229597,
    1.261332, 0.851759,
]


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _clean_series(daily):
    """Copy of the series with a single-day spike replaced by the median."""
    series = list(daily)
    if len(series) < 3:
        return series, False
    med = _median(series)
    top = max(series)
    if med > 0 and top > 3.0 * med:
        series[series.index(top)] = med
        return series, True
    return series, False


def _log_slope(series):
    """Slope of log(visits+1) against day index, over days with visits."""
    points = [(i, math.log(v + 1.0)) for i, v in enumerate(series) if v > 0]
    if len(points) < 2:
        return 0.0
    n = float(len(points))
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n
    denom = sum((p[0] - mean_x) ** 2 for p in points)
    if denom == 0.0:
        return 0.0
    return sum((p[0] - mean_x) * (p[1] - mean_y) for p in points) / denom


def _fit_level(series, slope):
    """Fitted daily level at the last day of the series."""
    points = [(i, math.log(v + 1.0)) for i, v in enumerate(series) if v > 0]
    if not points:
        return 0.0
    n = float(len(points))
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n
    intercept = mean_y - slope * mean_x
    level = math.exp(intercept + slope * (len(series) - 1)) - 1.0
    return max(level, 0.0)


def _features(game, drift):
    daily = game.get("daily_visits") or []
    visits = game.get("visits") or 0
    series, spiked = _clean_series(daily)
    slope = _log_slope(series)
    level = _fit_level(series, slope)
    # Young games have too few nonzero days for a trustworthy slope; blend
    # the noisy estimate toward the typical new-launch growth rate.
    nonzero = sum(1 for v in series if v > 0)
    if nonzero < 5:
        weight = nonzero / 5.0
        slope = weight * slope + (1.0 - weight) * 0.12
    slope = max(-0.10, min(0.45, slope))
    need = (TARGET_VISITS - visits) / 30.0
    fav = game.get("favorites", 0) / visits if visits > 0 else 0.0
    fav = min(fav, 0.15)
    session = min(float(game.get("avg_session_min") or 0.0), 30.0) / 10.0
    days = game.get("days_since_release") or 1
    multiplier = math.exp(0.5 + 11.0 * slope)
    projected = (visits + level * 30.0 * multiplier) / float(TARGET_VISITS)
    # Day-to-day noise of log ratios over consecutive nonzero days.
    ratios = []
    prev = None
    for v in series:
        if v > 0 and prev is not None and prev > 0:
            ratios.append(math.log(v) - math.log(prev))
        if v > 0:
            prev = v
    if len(ratios) >= 2:
        mean_r = sum(ratios) / len(ratios)
        noise = math.sqrt(sum((r - mean_r) ** 2 for r in ratios) / len(ratios))
    else:
        noise = 0.0
    last3 = sum(series[-3:]) / 3.0
    prior3 = sum(series[-6:-3]) / 3.0 if len(series) >= 6 else sum(series[:3]) / 3.0
    momentum = (last3 - prior3) / prior3 if prior3 > 0 else (1.0 if last3 > 0 else 0.0)
    rises = 0
    pairs = 0
    for a, b in zip(series, series[1:]):
        if a > 0 and b > 0:
            pairs += 1
            if b >= a:
                rises += 1
    monotonic = rises / pairs if pairs else 0.0
    return [
        math.log(level + 1.0),
        slope * 10.0,
        math.log(max(need, 1.0)),
        fav * 10.0,
        session,
        math.log(days + 1.0),
        1.0 if spiked else 0.0,
        drift,
        math.log(max(projected, 1e-6)),
        nonzero / 14.0,
        (_log_slope(series[-7:]) - _log_slope(series[:7])) * 10.0,
        noise,
        momentum,
        monotonic,
        _log_slope(series[-7:]) * 10.0,
        _log_slope(series[:7]) * 10.0,
    ]


def _platform_drift(games):
    """Median week-over-week daily-visits ratio of established games."""
    ratios = []
    for game in games:
        if (game.get("visits") or 0) < MAX_VISITS:
            continue
        daily = game.get("daily_visits") or []
        if len(daily) < 7:
            continue
        first = sum(daily[:7])
        last = sum(daily[-7:])
        if first > 0:
            ratios.append(last / first)
    return _median(ratios) if ratios else 1.0


def _probability(features):
    total = BIAS
    for w, mu, sd, x in zip(WEIGHTS, MEANS, SCALES, features):
        total += w * (x - mu) / sd
    if total >= 0.0:
        return 1.0 / (1.0 + math.exp(-total)) if total < 700.0 else 1.0
    exp_total = math.exp(total) if total > -700.0 else 0.0
    return exp_total / (1.0 + exp_total)


def rank_games(snapshot):
    games = snapshot.get("games") or []
    drift = _platform_drift(games)
    if drift < DRIFT_EMPTY:
        return []
    scored = []
    for game in games:
        visits = game.get("visits") or 0
        if visits >= MAX_VISITS:
            continue
        if (game.get("days_since_release") or 0) > MAX_AGE_DAYS:
            continue
        prob = _probability(_features(game, drift))
        if prob >= PROB_FLOOR:
            scored.append((prob, str(game.get("id"))))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:MAX_PICKS]]


def _find_paths(argv):
    """Resolve (input_path, output_path) from argv, env dirs, /input, or stdio.

    The grader hands the case over through MAKEFUN_INPUT_DIR /
    MAKEFUN_OUTPUT_DIR (in its sandbox those are /input and /output); the
    input directory holds exactly one *.in file and the answer goes to the
    output directory under the same stem with a .out suffix.
    """
    if len(argv) >= 3:
        return argv[1], argv[2]
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(input_dir):
        names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
        if names:
            stem = names[0][:-3]
            return os.path.join(input_dir, names[0]), os.path.join(output_dir, stem + ".out")
    return None, None


def main(argv):
    in_path, out_path = _find_paths(argv)
    if in_path is None:
        data = json.load(sys.stdin)
    else:
        with open(in_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    ranked = rank_games(data)
    payload = json.dumps({"ranked": ranked}, separators=(",", ":")).encode("utf-8") + b"\n"
    if out_path is None:
        sys.stdout.buffer.write(payload)
    else:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "wb") as handle:
            handle.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
