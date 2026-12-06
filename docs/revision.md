# Reproducing the revised analyses

Run commands from the repository root. The reference tables and figures can be rendered using only the files in the repository. For a data-dependent run, obtain the three datasets, then complete preprocessing, training, feature extraction, candidate evaluation, deployment evaluation and the mirror and time-gap analyses in the [reproduction guide](reproduction.md). Use the same data root throughout. Revision runs write local intermediate arrays and participant records under `results/revision/`.

| Manuscript location | Analysis | Source and result |
| --- | --- | --- |
| IV-E, real wrist change | Rank identity and single-axis flips by cosine of the two mean acceleration vectors in each synchronized, single-activity window. Average within person, then across people. Repeat on each fold's training clients. Activity annotations determine window boundaries. | `src/iotj/revision/mirror_axes.py`, `mirror_axis_cosines.csv` |
| Tables III, VIII, IX | Personal versus global accuracy on paired wrists. Three calibration heads, pooled and in-fold development selection, and fixed settings. | `revision/wrist/run.py`, `wrist_summary.json` |
| Table VI(c) | Ditto and FedRoD compared with their own global models. FedALA evaluated with server BN and with client BN. | `revision/wrist/r23_global.py`, `revision/fedala/run_fedala.py`, `r23_results.json` and `fedala_r23_results.json` |
| Table X | Within-user seed averaging, paired decreases, quartiles and sign counts. | `revision/wrist/existing.py`, `summary.json` |
| Table XI, Appendix C | Restriction to activities shared across adaptation and scoring, followed by reweighting. | `revision/wrist/existing.py`, `existing_results.json` |
| IV-B, VI, Discussion | Replay on the same later scoring windows. F0 uses a pre-12-hour pool with an early cap. F1 and F2 finish local fitting and selection by hour 11. The fold's federated model stays frozen. F1 pools eligible users for selection. F2 selects on in-fold development clients. | `revision/forward/run_strict_forward.py`, `strict_forward_summary.json` |
| VII, VIII and Discussion | Count users harmed by switching on raw right-wrist windows, and compute the sleep-specific paired recall contrast. | `revision/wrist_switching.py`, `wrist_switching.json` |

Paths starting with `revision/` in the table are under `src/iotj/`. Reference JSON and CSV files are in `assets/published/revision/`. They contain cohort-level values. Original and revision bootstrap seeds are recorded in the statistical outputs. For comparisons appearing twice, the manuscript states which draws produced each interval.

## Commands with study data

```shell
python run.py revision mirror-axes
python run.py revision prepare
python run.py script scripts/build_priors.py
python run.py script scripts/export_table_vi.py
python run.py revision wrist --check-inputs
python run.py revision fedala --check-inputs
python run.py revision forward --check-inputs
python run.py revision wrist
python run.py revision fedala
python run.py revision forward
python run.py revision wrist-switching
```

The mirror-axis analysis requires the synchronized PAAWS windows and fold metadata from preprocessing. The preparation command trains the three PFL comparison methods, creates their predictions, evaluates the uncalibrated FedAvg head and builds the CAPTURE-24 counterfactual records. Its prerequisites are the main study outputs. Use `python run.py --dry-run revision prepare` to inspect its steps. Each input check opens representative files, validates dataset and checkpoint schemas, and checks cohort composition.

| Input used by the additional experiments | Local location |
| --- | --- |
| Unified recordings, timestamps, fold and window indices | `data/processed/{unified,split}/` |
| Client arrays and client mappings | `data/clients/` |
| Frozen wrist models, training segments and wrist features | `data/derived/paawsfl/` |
| CAPTURE-24 models and transformed features | `data/derived/main/`, `data/derived/sensor/` |
| Method-specific training and inference | `data/derived/train_algos/`, `data/derived/infer/` |
| Paired confusion matrices and selected settings | `results/decomposition/` |
| Baseline mirror and time-gap outputs | `results/paired_evaluation/` |
| Uncalibrated-head comparisons and per-person standardization | `results/candidates/results/a1/`, `results/standardization/results/` |

The source fingerprints saved by new runs identify that checkout's analysis scripts. The fingerprints in the reference summaries identify the original calculation. Before running the Table VI exporter, complete the baseline training, selection and inference commands in the `table-vi` stage.

The complete dependency order is provided by `python run.py reproduce --plan`. Normal revision runs write comparisons with published numbers to separate reports. `--strict-reference` enforces those comparisons explicitly. Runtime priors are read from `results/calibration/reference_priors.json`. Table VI(a,b) must be exported before the wrist summary. See [reproduction.md](reproduction.md).
