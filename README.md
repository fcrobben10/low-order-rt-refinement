# Learned Refinement of Low-Order Ray Tracing for Radio Map Generation

Code and result summaries for the paper **"【English title, to be finalized】"** (submitted to *Physical Communication*).

A low-order ray-tracing simulation (interaction cap 2) is run once, and a lightweight network restores the power that it
misses relative to a fourth-order simulation. On unseen city maps of RadioMapSeer, the refinement halves the error of the
second-order simulation at 1/8 to 1/23 of the cost of the fourth-order simulation.

The repository holds scripts and small result files only. Trained weights, training curves and logs, and the RadioMapSeer
data are not distributed; every number in the paper can be reproduced with the commands below.

## Contents

| Path | Content |
|---|---|
| `*.py`, `models/` | all scripts: data packing, models, training, evaluation, analyses and figures |
| `data_split/` | split indices of RadioMapSeer used in the paper (`pairs.npy`, `split.npy`, `tx.npy`, `test_idx.npy`, `val_sub_idx.npy`) |
| `results/final_eval2_summary.json`, `results/final_eval2_report.txt` | test-set results of every evaluated entry |
| `results/test_metrics_per_map.npz` | per-map sums on the 70 test maps for every entry (see below) |
| `results/paper_assets/`, `results/label_exp/` | inference timing, empirical model, gap statistics and mixed-label results |
| `winprop/` | how the WinProp timings were measured, the timing results, and the raw timing records |
| `third_party/` | licenses of included third-party code |

| Script | Purpose |
|---|---|
| `data_pipeline.py` | Dataset reader of the earlier code base; imported only by the smoke test of model_fixedgrid.py. |
| `eval_final2.py` | Test-set evaluation (each entry evaluated once): writes per-pair error sums to final_eval/ and the summary report; results/test_metrics_per_map.npz aggregates them per test map. |
| `label_check.py` | Additional checks of the mixed-label experiment (segment-wise label quality). |
| `label_exp.py` | Mixed-label experiment: training geometry-only predictors on refined maps (Section 4.4). |
| `make_assets.py` | Inference timing, test-set error histograms, empirical path-loss model, and the WinProp timing constants used in the cost analysis. |
| `make_figs3.py` | Plotting helpers; imported by sec2_train.py for the gap-statistics figure. |
| `make_figs4.py` | Figures 3 and 4 and Figure S2 (error tails and qualitative comparisons). |
| `make_figs4b.py` | Coverage misjudgment of the empirical model (Table 2). |
| `make_figs5.py` | Figures 1, 2, 5, 6 and Figure S1 (gap statistics, pipeline, cost-accuracy frontier, label efficiency). |
| `model_fixedgrid.py` | Proposed refinement network (dual-branch: global EDSR branch + full-resolution U-Net branch + pixel-wise head). |
| `pack_data.py` | Packs RadioMapSeer PNGs into .npy arrays (split, transmitter positions, building masks, path gains of each tier, occlusion depth). Run once. |
| `pmnet_baseline.py` | PMNet baseline (ResNet encoder + ASPP + decoder). |
| `run_batch4.py` | Configuration table (CFG) for all runs and batch presets stage6–stage14; defines the run-naming rule. |
| `sec2_stats.py` | Fidelity-gap statistics by occlusion depth (Section 2), shared helpers. |
| `sec2_train.py` | Fidelity-gap statistics on the training maps as reported in Section 2.3. |
| `train_unified3.py` | Training / validation module used for every run in the paper (models, data sampler, loss, logging). |
| `utils.py` | Coordinate helpers used by the refinement network. |
| `winprop_package.py` | Exports the two RadioMapSeer scenes used for the WinProp re-simulation and timing. |
| `wnet_baseline.py` | WNet baseline (two cascaded U-Nets, RadioUNet family). |

`models/` and `utils.py` are taken from LIIF (Y. Chen, S. Liu, X. Wang, "Learning Continuous Image Representation with Local Implicit Image Function", CVPR 2021, https://github.com/yinboc/liif); see `third_party/` for its license.

## Requirements

See `requirements.txt` (pinned versions) and `environment.txt` (the machine on which the results were produced).

```bash
pip install -r requirements.txt
```

## Data

The experiments use RadioMapSeer (https://radiomapseer.github.io; IEEE DataPort, doi:10.21227/0gtx-6v30): the base
dataset and its IRT2HighRes / IRT4HighRes extensions. Download them from the dataset page and pack them once:

```bash
python pack_data.py --rms <RadioMapSeer> --irt2_hr <IRT2HighRes> --irt4_hr <IRT4HighRes> --out <packed>
```

The resulting split must match `data_split/` (the last 70 maps are the test set, the 70 before them the validation set).

## Reproducing the results

```bash
# training (presets stage6-stage14; every configuration and its arguments are listed in CFG of run_batch4.py)
python run_batch4.py --preset stage7 --packed <packed>
# a single run, e.g. the proposed network on the order ladder, seed 0 (about 70 min on an RTX 5060 Laptop GPU)
python train_unified3.py --ladder L2 --model ours --mode x1f --steps 36000 --seed 0 --packed <packed>
# test-set evaluation (each entry is evaluated once; finished entries are skipped)
python eval_final2.py --packed <packed>
# analyses
python sec2_train.py --packed <packed>                                  # Section 2.3
python make_assets.py --stages latency,cdf,empirical --packed <packed>  # timing, error histogram, empirical model
python make_figs4b.py --packed <packed>                                 # coverage misjudgment of the empirical model
python label_exp.py; python label_check.py                              # mixed-label experiment
# figures of the paper
python make_figs4.py --packed <packed>; python make_figs5.py
```

Run names follow `<ladder>_<model>_<mode>[r][_g4m][_np][_d<k>]_n<steps>_s<seed>` (L2: IRT2HR to IRT4HR, the order ladder;
L3: legacy IRT2 to IRT4HR; `x1f`: native low-order map fed to the full-resolution branch; `r`: residual base for the
baselines; `np`: geometry only; `d<k>`: 1/k of the training maps).

## Per-map test metrics

`results/test_metrics_per_map.npz` holds, for each evaluated entry `<entry>` and each of the 70 test maps (`maps`),
the sums over all transmitters of that map, on street pixels and per occlusion stratum (o = 0, 1, >= 2, all):
`<entry>/S` sum of absolute errors and `<entry>/Q` sum of squared errors (normalized units; multiply by 100 for dB),
`<entry>/C` pixel counts, `<entry>/E` counts of pixels whose error exceeds each threshold in `ERR_DB`,
`<entry>/COV` coverage counts at each threshold in `TAUS_DB`
(columns: truth covered, input covered, prediction covered, missed by input, missed by input but repaired,
false by input, false by prediction, missed by prediction), and `<entry>/n_pairs`.
The MAE of an entry is `S[:, 3].sum() / C[:, 3].sum() * 100` dB; the per-map paired tests of the paper use the per-map
ratios.

## Main results (test set: 70 maps x 80 transmitters, street pixels)

| Method | MAE (dB) | Coverage misjudgment (%) |
|---|---|---|
| IRT2HR (second-order simulation) | 0.873 | 2.14 |
| IRT2HR + refinement (3 seeds) | 0.412 ± 0.005 | 1.06 |
| Legacy IRT2 | 4.357 | 10.96 |
| Legacy IRT2 + refinement (3 seeds) | 0.880 ± 0.011 | 1.96 |
| Geometry-only predictor (proposed network, same labels) | 1.365 | 2.71 |

The cost per map of IRT2HR + refinement is 1/8.3 (moderate scene) to 1/23 (complex scene) of IRT4HR
(`winprop/timing_results.csv`).

## Citation

```
【to be added after acceptance】
```

## License

Code: MIT (see `LICENSE`); third-party code keeps its own license (`third_party/`). RadioMapSeer is subject to its own
license; please cite it when using `data_split/`.
