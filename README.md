# 0/1 Knapsack Blitz: Fastest Solver Wins

[![make.fun · u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/hyrenk722/knapsack-blitz-entry/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/hyrenk722/knapsack-blitz-entry/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact 0/1 knapsack solver in Python 3.13, standard library only, for the
[make.fun bounty](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313).

## How it works

`main.py` reads the batch file mounted under `/input`, writes one optimal
total value per case to `/output/<id>.out` (stdin is closed, stdout is not
read). Per case, after dropping items heavier than `W` and items of value 0:

- usable items all fit → their total value;
- `n × W ≤ 2,000,000` → DP over capacities (list-comprehension inner loop);
- `n × total value ≤ 2,000,000` → DP over values (minimum weight per value);
- `n ≤ 30` → meet in the middle with dominated subsets pruned;
- otherwise → Pareto-frontier DP (safety net; the kit's bounds rule it out).

Every answer is the exact optimum — no greedy, no heuristic.

## Run

```sh
python3 main.py   # reads /input/<id>.in, writes /output/<id>.out
```

## License

MIT — see [LICENSE](LICENSE).
