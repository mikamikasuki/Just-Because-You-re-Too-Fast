# Data for Just Because You're Too Fast

The tables contain the observations and derived measurements used in the paper and its supplement. The numerical simulation records are in `data/`, `legacy/`, and `reproduction/`. The tables used to compute and plot reported results are in `analysis/`. Files ending in `.gz` are gzip-compressed CSV or JSON/JSON Lines, as indicated by the inner extension.

The aligned `case-*` and `call-*` identifiers are release identifiers. The paired model table contains numerical scores and feasibility labels. The direct-command tables contain probabilities and recorded physical outcomes. Reported failure, time, and risk measurements retain their original values.

Run from the repository root with Python 3.10 or later.

```sh
python -m pip install numpy pandas scipy
python examples/policy_sets.py
python reproduction/check.py
python reproduction/lp_check.py
```
