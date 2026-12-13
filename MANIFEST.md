# Manifest — which file backs which number

Every number in the paper is read from a stored file in `logs/`. This table maps
the paper's elements to the script that produces the file and to the file itself,
so that a reader can check a specific claim without rebuilding the whole suite.

Paths are relative to the repository root. Files ending in `.gz` must be unpacked
first (`python tools/unpack.py <substring>`). Commands assume `tools/unpack.py`
has been run and that the working directory is the repository root.

## Tables

| table | content | produces | stored evidence |
|:--|:--|:--|:--|
| **Table S2** | the decision unit, specified to the point where an independent implementation would agree: the action box, the twenty-two observation entries, the outcome function, the arm generator, the dispersion scale | restates the code; no fit | `code/sampler.py`, `code/mujoco_adapter.py` |
| **Table 1** | tail-share relation: seven horizons, `gain` and scalar `R^2` linear in `t/(1-t)` at a fixed plan length. The `sd(gain)` column is three independent dataset draws per horizon | `code/_scan_tail.py` (draw 0), `code/_scan_tail_seeds.py` (draws 1 and 2) | `logs/tail_scan/ds_H04_m3.json.gz` through `ds_H10_m3.json.gz`, `logs/tail_scan/tail_scan.csv`, `logs/tail_scan/ds_H*_m3_s0{1,2}.json.gz`, `logs/tail_scan/tail_scan_seeds.csv.gz` |
| **Table 2** | joint decomposition of the quadratic: each row adds blocks to the 32-term linear base | `code/_ablation_terms.py`, `code/_block_combo.py` | `logs/ablation_terms.json`, `logs/block_combo.json` |
| **Table 3** | rank curve on three horizons, plus the explicit 230/275 rungs | `code/_lrb_final.py --configs m3 H4 H8` | `logs/lrb_final.json` (summary: `logs/lrb_table.json`) |
| **Table S1** | the three quantities on two domains | `code/_domainb_generate.py`, `code/_domainb_eval.py` | `logs/domainb_eval.json`, `logs/domaina_diag.json`, `logs/domainb_diag_m3.json`, `logs/domainb_diag_h4.json` |

The numbering follows the published layout: **three tables and three
figures in the main text**, everything else cited as an S-number in the
supplement (sections S1--S11, tables S1--S2, figures S1--S5). Section
numbers in the last table are main-text section numbers unless prefixed
with S.

Rank ceilings differ per configuration because the unconstrained block is
`d_obs x 3m`: `pl1` admits ranks 1-3, `pl2` 1-6, `pl4` 1-9. Passing a larger rank
raises inside the fit rather than silently truncating. The three plan-length
configurations carry Fig. S3b now rather than a table of their own.

## Figures

| figure | content | produces | stored evidence |
|:--|:--|:--|:--|
| **Fig. 1** | the decision unit and the three quantities, as a schematic | `code/sampler.py`, `code/run_suite.py` | the shipped datasets |
| **Fig. 2** | the interaction block is rank two: singular spectrum and the 139-coefficient fit | `code/_lrb_final.py`, `code/_lrb_spectrum.py` | `logs/lrb_final.json`, `logs/lrb_spectrum.json` |
| **Fig. 3** | the ladder of reference rankers on 360 evaluations, six configurations; the zero-parameter floor reaches DAR 0.8915 | `code/run_suite.py`, then `code/run_aggregate.py`; `code/_route_b.py` | `logs/suite/scene2_spec13/ev_*.json`, `logs/suite/scene2_spec13/aggregate.json`, `logs/route_b.json` |
| **Fig. S1** | which rivals the 139-coefficient model ties | `code/_lrb_vs_bilinear.py` | `logs/lrb_vs_bilinear.json` |
| **Fig. S2** | order is an approximation; the plan-length price of it is Fig. S3b | `code/_order_counterfactual.py --config m3`, then `--config pl4` | `logs/order_counterfactual.json`, `logs/order_counterfactual_pl4.json` |
| **Fig. S3a** | DAR against the share of the training split | `code/_curve_lrb.py`, `code/_curve_lowdata.py` | `logs/lrb_lowdata.json`, `logs/route_b_lowdata.json` |
| **Fig. S4** | actuation noise on the primary domain, four levels | `code/_noise_generate.py`, `code/_noise_eval_run.py` | `logs/noise_s05_eval.json`, `logs/noise_s10_eval.json`, `logs/noise_s25_eval.json` |
| **Fig. S5** | the three quantities on two domains, one panel each | `code/_domainb_eval.py` | `logs/domainb_eval.json` |

## Text claims

| section | claim | produces | stored evidence |
|:--|:--|:--|:--|
| 3 | the simulator is deterministic; replay drift 1.5e-12, noise floor 1e-6 | `code/gate0_replay.py`, `code/_replay_check.py` | `logs/gate0_mujoco_push3d.json` |
| 3 | metric definitions, chance level by permutation, gate results | `code/run_selftest.py`, `code/metrics.py` | `logs/selftest_*.log`, `spec/counterfactual_contract_v1.3.json` |
| 3 | cross-process reproducibility of the split and the fits | `code/check_cross_process.py` | `logs/xproc_A.json`, `logs/xproc_B.json` |
| 4.1 | leave-one-out 0.965, slope interval, through-origin fit; the odds and the tail steps are one affine pair, slope ratio exactly 3 | `code/_odds_stats.py` | `logs/tail_scan/tail_scan.csv` |
| S2 | gain by mechanism: projections 0.0006 to 0.0075, absolute lateral 0.0179 to 0.0615, across-step 0.0022 to 0.0048 | `code/_gain_decomp.py` | the seven `logs/tail_scan/ds_H*_m3.json` |
| S3 | plan-length sweep at a fixed horizon: four gains 0.0401 / 0.0290 / 0.0331 / 0.0358, no line in the odds (R2 0.33) or in the tail steps (0.06) | `code/_scan_mdim.py` | `logs/mdim_scan/ds_H06_m1.json`, `ds_H06_m2.json`, `ds_H06_m4.json`, `logs/mdim_scan/mdim_scan.csv` |
| 4.4 | seed-level cluster bootstrap: SE x1.92, paired difference -0.00003 with interval [-0.0011, +0.0011], H=8 at t=-3.3 | `code/_seed_level.py` | `logs/lrb_vs_bilinear.json` |
| 4.2 | the zero-parameter score occupies 91% of the metric's range | `code/_route_b.py` | `logs/route_b.json` |
| 4.3 | state curvature moves DAR by -0.0005; plan curvature supplies 29% | `code/_ablation_terms.py` | `logs/ablation_terms.json` |
| 4.4 | the 198-term block and its 62-term rank-two fit agree to 5e-6 | `code/_lrb_vs_bilinear.py` | `logs/lrb_vs_bilinear.json` |
| 4.4 | arm separation along the ladder (0.031 → 0.095) | `code/_gap_table.py` | the datasets themselves |
| 4.5 | the top singular share is 0.502 ± 0.075; plan weights identical across steps (0.9993) | `code/_lrb_spectrum.py` | `logs/lrb_spectrum.json` |
| 4.5 | six orderings per plan move the outcome by 7.5e-4, 0.76% of substitutions flip the leader | `code/_order_counterfactual.py --config m3` | `logs/order_counterfactual.json` |
| 4.5 | at plan length four: sd 5.0e-4, 5.5% of the gap, 0.78% flips, 0.22% joint-limit clips | `code/_order_counterfactual.py --config pl4` | `logs/order_counterfactual_pl4.json` |
| 5.2 | rank-one participation ratio against an arm-shuffled null | `code/_rank1.py`, `code/_rank1_null.py` | `logs/rank1.json`, `logs/rank1_null.json` |
| 4.6 | the fitted rank-two block transfers from the closed-loop to the open-loop convention | `code/_lrb_transfer139.py` | `logs/lrb_transfer139.json` |
| 4.4 | penalty sensitivity: tripling the shrinkage on the same 139 coefficients costs 0.0032 | `code/_lrb_sweep.py` | `logs/lrb_sweep.json` |
| 4.1 | three independent dataset draws: odds slopes 0.0175 / 0.0263 / 0.0269, each at `R^2` >= 0.986; the seed means give 0.0236 at `R^2` 0.988 and leave-one-out 0.970 | `code/_scan_tail_seeds.py` | `logs/tail_scan/tail_scan_seeds.csv.gz`, `logs/tail_scan/ds_H*_m3_s0{1,2}.json.gz` |
| 4.7 | actuation noise: the structure gain falls from 0.0292 to 0.0161 while the effective rank stays 3.40 and the rank curve keeps its turn at two | `code/_noise_generate.py`, `code/_noise_eval_run.py`, `code/_domainb_eval.py` | `logs/noise_s05_eval.json`, `logs/noise_s10_eval.json`, `logs/noise_s25_eval.json` |

## Datasets

| directory | content |
|:--|:--|
| `data/suite/scene2_spec13/` | 108 datasets: 9 configurations x 12 seeds x 96 episodes |
| `data/pilot_*.json.gz` | the four pilot datasets, kept for the record; no published number depends on them |
| `logs/tail_scan/ds_H*_m3_s0{1,2}.json.gz` | fourteen datasets: the second and third draw at each horizon, behind the `sd(gain)` column of Table 1 |
| actuation-noise datasets | **not shipped** (600 MB of JSON across three levels). `python code/_noise_generate.py --levels s05` rebuilds one level of 36 |

Each dataset carries its own provenance in `meta`: the configuration it was
generated under (`H`, `plan_len`, `proposal_sigma`), the scene tag, the episode
count and the dataset seed. `ensure_dataset()` in `code/run_suite.py` refuses to
reuse a file whose `meta` does not match the requested configuration, so a stale
cache cannot be mistaken for the right dataset.

## Regenerating from scratch

```bash
python tools/unpack.py
python code/run_suite.py --configs m3 --seeds 0 1        # datasets + evaluations
python code/run_aggregate.py                             # aggregate over splits
python code/_lrb_final.py --configs m3 H4 H8 --out lrb_final.json
python code/_order_counterfactual.py --config m3
python code/_scan_tail_seeds.py                       # draws 1 and 2
python code/_noise_generate.py --levels s05            # 36 noisy datasets
```

The commands in this file are the ones that were used; the ones that were re-run
from a clean copy of this tree are listed in the README's verification table.
