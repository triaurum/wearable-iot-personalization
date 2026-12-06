# Experiment stages

Run commands from the repository root. The CLI sets dataset paths, chooses the original computation units and uses the active Python interpreter. Defaults use seeds 0, 1 and 2, with five held-out folds. `configs/experiment.json` and `configs/datasets.json` record the published settings; the corresponding modules implement those settings.

| Command | Prerequisites | Output |
| --- | --- | --- |
| `preprocess` | Original datasets | `data/processed/`, `data/clients/` |
| `train --cohort participating` | Processed data and client arrays | Per-dataset global models and checkpoints |
| `train --cohort unseen` | The same client arrays | CAPTURE-24/PAAWS held-out-fold models |
| `features` | Corresponding trained models | `data/derived/` feature and prediction caches |
| `evaluate --analysis candidates` | Both cohorts' caches | Selected settings, same-window contrasts and sensor-transform results |
| `script scripts/build_priors.py` | Client arrays and split metadata | `results/calibration/reference_priors.json` |
| `evaluate --analysis deployment` | Candidate outputs and generated calibration priors | Final calibrated-prior decomposition and participant metrics |
| `evaluate --analysis mirror` | Deployment outputs, PAAWS signals and models | Paired right-wrist reflection results |
| `evaluate --analysis time-gap` | Deployment outputs and window timestamps | Registration/scoring gap results |
| `evaluate --analysis controls` | Adaptation features and selected settings | Equal-budget and controlled-prior comparisons |
| `evaluate --analysis standardization` | CAPTURE-24 unseen candidate outputs | Same-window counterfactual standardization |

CAPTURE-24 seed 0 requires the F1 checkpoint before calibration; `train` runs that step automatically. The global models use 480 FedAvg rounds, shared batch normalization, layerwise BN recalibration and CCVR. Held-out clients do not participate in their fold's global training. The local head grid uses epochs 1/3/10/30 and learning rates 0.001/0.005/0.02/0.05.

Generate the current-run priors with `python run.py script scripts/build_priors.py` before deployment evaluation. Deployment evaluation reads `results/calibration/reference_priors.json`. The bundled `configs/reference_priors.json` supplies the original study's reference values for comparison. Seeds are averaged within participant before participant-level confidence intervals. Input manifests and source fingerprints prevent reusing stale cached results after inputs change. Use a separate output workspace when changing source code or datasets.

Generated outputs are grouped under `results/<stage>/`; larger features and prediction arrays are under `data/derived/`. The main final summary is `results/decomposition/summary.json`, with participant metrics in `results/decomposition/units/`. Dataset-specific training checkpoints are under `results/` or `data/derived/paawsfl/models/`.

The source also includes comparison-method and rotation-augmentation units in `personalization/` and `candidates/`, the full standardization analysis in `standardization/`, and device benchmarking in `candidates/edge/`. An individual unit can be run with `python run.py script src/iotj/<module>/<file>.py ...`. These analyses require their own trained models and cached inputs; run the main stages before invoking them.

`tables` and `figures` read the bundled published aggregate results. They are useful for checking the paper's presentation independently of expensive training. They do not substitute for the dataset-dependent stages above. Data-independent tests cover numerical kernels, PAAWS rule identities, repository paths and the CLI.

The additional analyses and final table numbering are documented in [Revision experiments](revision.md).
