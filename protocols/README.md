# Experimental protocols

This reference transcribes the settings used for the analyses in the paper and Supplement A–H. The Qwen revisions below are immutable checkpoint identifiers. The remaining definitions describe the reported configurations and have no claimed preregistration date. Numerical seeds, tolerances and solver options are listed in [experiment-config.csv](experiment-config.csv).

## Physical tables and scoring

- Supplement A, B and H. The pushing example uses eight layouts, four nominal friction settings (0.12, 0.18, 0.28 and 0.44) and speeds from 100 to 450 mm/s in steps of 50. The common random seed keeps standardized perturbations aligned across speeds and surface settings. The axial error limit is 20 mm and the delay allowance is 110 ms.
- Supplement H. Seven insertion layouts use eight commands at 10–80 mm/s. The four material limits (45, 55, 65 and 75 N) rescore the same force trace. The delay allowance is 55 ms. Completion requires reaching insertion depth by 6 s. Pushing requires completion before 14.99 s and tilt at most 45 degrees.
- The reported MuJoCo version is 4.0.1. Score safety from completion and rounded load at or below the applicable limit. A hit also requires rounded duration within the allowance of the fastest safe command in the same world. Round times to milliseconds and loads to integer units with ties to even. An empty safe row gives no hits.
- Supplement B and H. The 24 shelf layouts pair the scalar and linear report calculations on the same layout. The lift and pushing action-menu studies use a 5% risk budget. Read the exact layout values in [linear-exact.csv](../analysis/linear-exact.csv).

## Guard timing, model error and probing

- Supplement D. Guard timing comparisons use corresponding early and late strokes from the same workcell, placement and configuration. Force is evaluated against the clock model. The Drake model study evaluates the declared load bands and tracks cases that fall outside them.
- The one-stream probe experiment uses 61 frequencies from 0.10 to 0.70, three savings ratios, and four log error levels. Each combination uses 512 sample paths and common seed 1991. Record discovery cost at the first scheduled certificate.
- IKUN uses two independent Bernoulli streams, a risk budget of 0.05, a time allowance of 100 ms and coverage error 0.05. Test a policy over the current confidence box at the scheduled looks. Stop when its risk and worst delay are certified, or abstain at the final look. The reported cap is 190,988 combined probes.

## Direct-command checkpoints and interface

| Checkpoint | Revision |
| --- | --- |
| `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |

- Supplement E and H. Use the checkpoint's chat template, zero-shot prompts, evaluation mode, BF16 weights, scaled dot-product attention, left padding and batch size 12. Measure the next-token distribution over the eight command digits by converting their logits to double precision and normalizing them.
- Score five report types. No information gives all four settings, Tag adds an irrelevant bit, Near groups adjacent settings, Cross interleaves settings and Full gives a singleton. The three renderings are raw loads, signed load margins, and raw rows in the fixed order 5, 2, 7, 4, 1, 8, 3, 6.
- Each model receives 495 primary inputs. Execute the mode and one seeded draw. Restart NumPy seed 1607 for each checkpoint and reuse a draw across compatible settings. The displayed-zero intervention keeps physical slack fixed while shifting both the displayed score origin and the comparison cutoff. The reported layout bootstrap uses 20,000 repetitions with seed 317.

## Paired controller evaluation

- Supplement E. Match Opus and Sonnet by input, mode, repetition, workcell, interface and protocol with matched tool access and medium effort. The archive identifies Claude Opus 5.5. Sonnet was accessed under a service alias without an immutable revision recorded.
- Score the returned policy against 3.125 ppm risk and 100 ms delay. Test affine risk at the corners and regret against an informed LP on a 1/64 lattice plus evaluation laws. Report the continuously feasible cohort separately from the two-decimal cohort. In the latter cohort, a successful output supplies a finite-grid feasibility witness.
- Use 20,000 complete base-level bootstrap resamples with seed 225. For the policy-class diagnostic, check whether the zero-risk class can meet the deadline before measuring optimization error within that class.

## Distributional decoding and contact transfer

- Supplement F and G. On each nominal report fibre, preserve each world's original hit probability when evaluating replacement command distributions. Compare nominal risk and duration separately. The independent replay checks 990 nominal risk objectives and the three prefix allowances 0, 0.05 and 1 for each input.
- Average uniformly over models, layouts, formats and report types, then over messages within type and compatible worlds within message. For transfer, give each of the eight new perturbations equal weight. Keep the original command distribution fixed and rescore safety and hits on the new physical tables.
- The calibration analysis was designed after reviewing aggregate transfer results. Hold out each perturbation in turn, and calibrate on the next 0, 1, 2, 4 or 7 perturbations in cyclic order. Keep the held-out perturbation out of both the objective and the constraints. Report this calibration analysis separately from fixed-distribution transport.
