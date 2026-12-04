# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/wahyunp26-source/undervisited-radar-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/wahyunp26-source/undervisited-radar-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An entry for make.fun's `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
competition ([bounty link](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)):
an offline Python program that reads one JSON snapshot of Roblox game records
and writes a ranked shortlist (at most 10) of the games under 25,000 total
visits most likely to pass 100,000 visits within the following 30 days.

## How it works

For every eligible game (under 25,000 visits, released within the last
60 days) the program:

1. Cleans the 14-day visit series — a single-day spike (one day more than
   3x the series median) is replaced by the median, so a one-day viral
   spike that fades cannot masquerade as growth.
2. Fits a log-linear growth rate over the days with real visits and takes
   the fitted level at the last day as the current daily rate.
3. Projects the next 30 days with that growth rate (capped), then scores
   the game by its projected final visits against the 100,000 bar, boosted
   by staying-power signals (favorites share, average session length) and
   by the platform-wide drift of the week (established games' week-over-week
   ratio tells a viral week from a quiet one or a dead week).
4. Emits only games whose projected final clears the bar, strongest first —
   and emits an empty list when nothing clears it, because in a week where
   nothing breaks out any pick scores zero.

## Run

The grader runs it once per case with the snapshot at `/input/<id>.in` and
expects the answer at `/output/<id>.out`. For local testing the same
convention works, or pass paths explicitly:

```sh
python3 main.py /path/to/case.in /path/to/answer.out
# or: python3 main.py < case.in   (writes {"ranked": [...]} to stdout)
```

Pure Python standard library, deterministic: two runs on the same input
write byte-identical output.
