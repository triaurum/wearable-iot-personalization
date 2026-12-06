# Raw-data reproduction

Place the provider datasets in the layout described in [data.md](data.md). Use Python 3.13 on Windows and the documented CUDA environment for training. The main entry point accepts an external data directory:

```shell
python run.py --data-root D:/wearable-data reproduce --plan
python run.py --data-root D:/wearable-data reproduce
```

The plan prints every subprocess in dependency order. The execution status is written atomically to `results/reproduction/status.json` with one record per command. A failed command returns a nonzero exit code and leaves later steps waiting. A stage subset records `full_run=false`. Completed model and feature units can be reused by their existing resumable entry points. Use a fresh checkout and output tree after changing scientific settings or data.

| Stage | Computation |
| --- | --- |
| preprocess | Window and split all three datasets, then build client arrays. ExtraSensory reads the shared unified input directly. |
| main-training | Participating and held-out federated models for CAPTURE-24 and PAAWS, and supporting ExtraSensory models. |
| main-features | Matching model features, predictions and timestamps. |
| candidates | Head and bias fitting, calibration comparisons, transformed sensing and PAAWS scoring. |
| priors | Actual client class counts, CCVR virtual counts and the original candidate-reference proportions for this run. |
| deployment | Calibrated candidate evaluation on common scoring windows, paired participant statistics and confusion matrices. |
| paired-controls | Mirror, time-excluded fitting, common-activity, class-recall and equal-budget analyses. |
| table-vi | Centralized and held-out centralized models, head/full and kNN selection, augmentation, comparison-method training and inference, followed by Table VI(a,b) export. |
| revision | Mirror-axis scores, held-out calibration, own-global rotation references, forward-only replay, coverage and switching counts. |
| export | Fresh numerical tables I-XI, machine-readable results and all six figure sources. |

For example, after training outputs already exist:

```shell
python run.py reproduce --from-stage table-vi --to-stage export
```

A stage subset requires outputs of earlier stages. The command does not create missing scientific inputs from reference data.

## Table VI

`baselines/train_central.py` trains the full-client centralized reference. `personalization/y_train.py` trains one model for each training seed and held-out fold. Both use the original 40 epochs, SGD learning rate 0.005 and batch size 64.

The workflow runs head/full and kNN phase A on enrollment windows, applies pooled and individual selection, then runs phase B. `knn/select_knn.py` retains the original tie-breaking rule. It checks participant coverage and the complete finite parameter grid. FedBABU full fine-tuning is selected using its enrollment grid in the Table VI exporter. FedRep uses learning rate 0.01.

```shell
python run.py script scripts/export_table_vi.py --workers 8
```

The exporter requires computed inputs for all 13 personalization configurations, six global configurations and all three seeds. Missing or mismatched inputs fail with a path and cause. Outputs in `results/table_vi/` include unrounded seed metrics, aggregate JSON, selected settings and TeX panels. Common-global and own-global comparisons use their respective model outputs.

## Current-run tables and figures

After all analyses finish:

```shell
python run.py tables --source computed
python run.py figures --source computed
```

Numerical tables are generated in `results/reproduction/tables/`. Table I reuses the algorithm definitions. Tables II-XI use the current preprocessing, metrics and statistical outputs. Their generated formatting is intended for inspection and comparison with the article. The article's final typeset table fragments remain in `paper/tables/`.

Fresh plotting inputs are saved in `results/reproduction/data/`. Figures 1 and 2 are schematic SVGs. Figures 3-6 use the current result values and saved intervals. Original reference rendering remains available through the default `tables` and `figures` commands.

## Comparison with the original study

Normal revision runs record differences from the published values in `reference_comparisons` reports. This allows newly trained models to produce their own results. Checks for matching labels, participant identities, windows, checkpoints, caches and within-run calculations remain enforced.

```shell
python run.py revision wrist --strict-reference
python run.py revision fedala --strict-reference
python run.py revision forward --strict-reference
```

Use strict reference mode when checking the original study's exact models and inputs. The same option is available through `IOTJ_STRICT_REFERENCE=1`. Public reference numbers and the runtime calibration-prior file have separate paths. Runtime priors are derived from client arrays. For PAAWS, the calibration counts use capped training arrays while the original candidate priors use the full adaptation pools.

## Short functional check

In a separate checkout, put two to six complete CAPTURE-24 recordings and the annotation dictionary in `trial-data/raw/capture24/`. Run:

```shell
python run.py --data-root trial-data preprocess --dataset capture24 --workers 3
python scripts/smoke_c24.py --data-root trial-data --disposable-clone
```

The second command writes a diagnostic report under `results/smoke/c24/`. To exercise the additional analysis routines, pass the completed run directory to `scripts/smoke_analyses.py --prior-run <run-directory> --disposable-clone` in a fresh checkout.

Reference rendering uses saved study results. Short runs on subsets of all three datasets exercised preprocessing, training and scoring. A fresh run from raw recordings through every seed and fold to the final tables and figures has not been verified.
