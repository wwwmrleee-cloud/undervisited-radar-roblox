[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/wwwmrleee-cloud/undervisited-radar-roblox/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/wwwmrleee-cloud/undervisited-radar-roblox/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

An offline forecaster for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout** bounty ($500 in USDC): given one JSON snapshot of Roblox game records, it ranks the new titles under 25,000 total visits most likely to pass 100,000 visits within the following 30 days.

Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

## How it works

- **Robust growth fit.** Each game gets a log-linear growth slope and current level from its 14 daily visit counts, with a one-day spike day excluded from the fit — a single viral day that fades within days is not growth.
- **Logistic breakout model.** Every eligible game is scored from its slope, level, how far its projected 30-day total sits from 100k visits, favorites share, session length, age, spike shape and the week's platform drift. The weights were fitted on the 12 public practice snapshots and validated leave-one-snapshot-out: 72/96 dev points, 9 of 12 practice weeks passing the 0.4 bar (in-sample 92/100).
- **Week-kind awareness.** The week's drift (established games' total visits, last 3 days vs first 3) estimates how many breakouts the week holds. A week drifting down hard gets an empty list — in a week where nothing breaks out, any pick scores 0 and an empty list scores 1.
- **List length by expected score.** The number of picks (0–10) maximises the expected score under the model's probabilities and the expected breakout count, so quiet weeks get short lists and viral weeks get full ones.

## Run

The grader runs `python3 -P -s main.py` with the snapshot at `/input/<id>.in`; the answer lands in `/output/<id>.out` as `{"ranked": ["g123", ...]}`. It also works from stdin/stdout for local testing:

```sh
python3 main.py < snapshot.json
```

Pure Python 3 standard library, deterministic, no network, runs in milliseconds on a 300-game snapshot.

## Try make.fun

https://make.fun/r/x0yy8q40
