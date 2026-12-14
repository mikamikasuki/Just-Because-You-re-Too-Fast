# Just Because You're Too Fast: The Physical World Decides What a Robot Must Know

This repository accompanies the paper on Action-Sufficient Knowledge (ASK). It contains the code and data for evaluating which distinctions a robot controller needs, whether an agent uses that information, and how a command distribution trades off successful execution against physical risk.

## Reproduce the reported analyses

Use Python 3.10 or later. Run these commands from the repository root.

```sh
python -m pip install numpy pandas scipy
python examples/policy_sets.py
python reproduction/check.py
python reproduction/lp_check.py
```

The Figure 1 example uses only the Python standard library. The two remaining scripts replay the reported analysis from the released tables. They require no model endpoint, credentials, or simulator installation.

| Entry point | Output |
| --- | --- |
| `examples/policy_sets.py` | Safety, delay, report partitions and decoder endpoints for the four-surface example |
| `reproduction/check.py` | Linear-report penalty, probe cost, paired controller results, displayed-zero effect and contact-transfer results |
| `reproduction/lp_check.py` | Independent linear-programming checks of 990 nominal risk objectives and 2,970 prefix-constrained duration objectives |

## Data and protocols

- [Data guide](DATA.md) describes the data layout and release identifiers.
- [Experiment protocols](protocols/README.md) records the model revisions, physical scoring rules, sampling plans and analysis settings used in the paper.
- [Machine-readable settings](protocols/experiment-config.csv) lists seeds, budgets, tolerances and solver settings.

All physical results in this release come from simulation. The replay starts from stored observations and model scores.
