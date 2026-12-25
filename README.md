# Exact Set Cover Benchmark (Python)
[![make.fun · u-luna-dev-exact-set-cover-benchmark-python-1efc1918](https://make.fun/badge/u-luna-dev-exact-set-cover-benchmark-python-1efc1918.svg)](https://make.fun/bounty/u-luna-dev-exact-set-cover-benchmark-python-1efc1918?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-exact-set-cover-benchmark-python-1efc1918) [![rank](https://make.fun/badge/u-luna-dev-exact-set-cover-benchmark-python-1efc1918/15315980484c-lgtm/set-cover-python-makefun/rank.svg)](https://make.fun/bounty/u-luna-dev-exact-set-cover-benchmark-python-1efc1918/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-exact-set-cover-benchmark-python-1efc1918) [![reward](https://make.fun/badge/u-luna-dev-exact-set-cover-benchmark-python-1efc1918/15315980484c-lgtm/set-cover-python-makefun/reward.svg)](https://make.fun/bounty/u-luna-dev-exact-set-cover-benchmark-python-1efc1918?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-exact-set-cover-benchmark-python-1efc1918)

Exact minimum set cover for a batch of instances, as fast as possible
in pure Python (standard library only).

## How it works

`main.py` reads the single `.in` file in the input directory
(`MAKEFUN_INPUT_DIR`, default `/input`) and writes the matching `.out`
file in the output directory (`MAKEFUN_OUTPUT_DIR`, default `/output`):
one line per instance, the fewest subsets covering the universe, or
`-1` when some element is in no subset.

Per instance, subsets become integer bitmasks and elements are
renumbered by ascending frequency, so the lowest set bit of an
uncovered mask is always an element held by the fewest subsets.  A
greedy cover gives an upper bound; ceiling, largest-subset-size and
multi-start element-packing bounds give a lower bound.  When they
differ, an iterative-deepening depth-first search decides whether a
cover of k subsets exists for k = lower bound, lower bound + 1, ...,
branching on that rarest uncovered element, pruning with a dynamic
maximum-gain bound (including a minimum-gain filter on branching
picks), dropping dominated branching options, and memoising failed
uncovered sets.

## Tests

```
python3 test_main.py          # 4500 random small instances vs brute
                              # force, edge cases, file I/O
python3 test_main.py --bench  # simulated hidden-style batches
```
