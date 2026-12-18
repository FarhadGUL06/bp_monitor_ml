# Blood-pressure estimation pipeline

Code that produced the blood-pressure results reported in the companion *Sensors*
article (https://doi.org/10.3390/s26175563), from
dataset filtering to the final tables and figures. It is released so the reported
numbers can be audited and reproduced; it is not needed to build or operate the
instrument.

- Instrument (hardware, firmware, acquisition software, force calibration): https://github.com/FarhadGUL06/bp_monitor_device
- Participant dataset: https://doi.org/10.5281/zenodo.21490890

## Dataset (not copied here)

Download the dataset from Zenodo (https://doi.org/10.5281/zenodo.21490890), extract
`measurements.zip` next to `metadata.csv`, and tell the pipeline where it is:

```bash
export BP_DATA_DIR=/path/to/dataset          # Linux / macOS
$env:BP_DATA_DIR = "C:\path\to\dataset"      # Windows PowerShell
python paths.py                              # prints the folders it found
```

Without `BP_DATA_DIR` the pipeline looks in `data/` (git-ignored). All scripts resolve
their paths from their own location, so they can be started from any folder.

## Layout

| Folder | Content |
| --- | --- |
| `paths.py` | Single place where dataset, result and figure locations are defined |
| `1_sqi_filtering/` | `dataset_prefiltering.ipynb`: the signal-quality filter that produced the published dataset |
| `2_models/` | Feature extraction, models, cross-validation, personal calibration, result aggregation |
| `3_figures_tables/` | Bland–Altman plots, confidence intervals, per-participant errors, stratification, stability–error correlation, split manifest, calibration-only baseline |
| `4_device_characterization/` | Acquisition timing and zero-load baseline drift, measured from the published recordings |
| `results/` | Summary tables; `results/fold_results/` holds the per-fold and per-recording outputs everything else is computed from |
| `figures/` | Generated figures |
| `exploratory/` | Earlier experiments and notebooks, superseded by `2_models/`; kept for completeness, not maintained |
| `data/` | Optional local dataset location (empty, git-ignored) |

Install dependencies with `pip install -r requirements.txt`.

## 1. Signal-quality filtering

`1_sqi_filtering/dataset_prefiltering.ipynb` reduced the 1,291 recordings that had a
saved cuff reference (ramp-down 643, ramp-up 648) to the 1,274 published recordings
(634 and 640). Its exclusion rules are listed in the notebook's first cell. Only the
filtered recordings are published, so this step cannot be re-run on the public data;
the notebook documents how the dataset was derived. Because both
`1_sqi_filtering/dataset_prefiltering.ipynb` and `2_models/signal_processing.py` retain
the hardcoded force-calibration coefficients (`FACTORY_OFFSETS` and `Coeffs`) of the
reference data-collection device (`dev1`), the force-to-pressure conversion applies
unchanged only to recordings from that device. Although the released acquisition
software (https://github.com/FarhadGUL06/bp_monitor_device, `software/`) can now load
another unit's `coefficients.json`, running the filter or feature extraction on
recordings from another unit requires updating those coefficients to match that unit.

## 2. Models and evaluation (`2_models/`)

| File | Purpose |
| --- | --- |
| `signal_processing.py` | Force-to-pressure conversion, pulse extraction, pulse-level quality checks |
| `model_layouts.py` | Random Forest, XGBoost, MLP and 1D-CNN definitions |
| `evaluation.py` | MAE, mean error, SD, percentage within 5/10/15 mmHg |
| `global_training_crossval.py` | Participant-level K-fold cross-validation without personal calibration: all recordings of a participant are in either the training or the test fold |
| `user_training_oof.py` | Out-of-fold personal calibration: the global model is trained on the other folds; for each test participant, N recordings estimate a personal bias that is subtracted from the predictions for that participant's remaining recordings |
| `run_experiment_global.sh`, `run_experiment_user.sh` | Batch runs over models, phases, K and N |
| `aggregate_results.py` | Builds `results/master_global_summary.csv` and `results/master_hybrid_summary.csv` |
| `analyze_global.py`, `analyze_user.py` | Print per-configuration summaries from `results/fold_results/` |

### Recording counts

| Stage | Ramp-down | Ramp-up | Total |
| --- | --- | --- | --- |
| Published dataset (after `1_sqi_filtering`, motion limit 15 mmHg) | 634 | 640 | 1,274 |
| Used by the models: `signal_processing.preprocess_file_sqi` repeats the same checks with a stricter motion limit (mean deviation from the guidance ramp ≤ 10 mmHg) | 613 | 609 | 1,222 |
| Personal calibration (N = 1): one recording per participant, used only to estimate the participant's bias | 48 | 48 | 96 |
| Evaluated with personal calibration | 565 | 561 | 1,126 |

There is no separate validation set. Cross-validation is by participant (K = 10):
in each fold the models are trained on the recordings of about 90 % of the
participants and tested on the remaining participants, so every recording is
predicted exactly once by a model that never saw that participant. Models are
trained for a fixed number of epochs/iterations without early stopping.

The reported configuration (1D-CNN, ramp-down, N = 1, K = 10) is the first row of
`results/master_hybrid_summary.csv`.

### Reproducing tables vs. retraining

* **Reproducing agreement tables and figures (`3_figures_tables/`):** Scripts such as
  `participant_level_statistics.py`, `advanced_bland_altman.py`, and
  `calibration_only_baseline.py` read the archived per-recording predictions in
  `results/fold_results/` (paired with the published dataset and `results/split_manifest.csv`)
  and reproduce the reported metrics, confidence intervals, and plots exactly.
* **Stochastic retraining (`2_models/`):** Re-running `global_training_crossval.py` or
  `user_training_oof.py` uses fixed seeds for fold splitting and classical models
  (`RANDOM_SEED = 42`), but TensorFlow training for the 1D-CNN (`model_layouts.py`) is
  not seeded; re-training therefore yields numerically different predictions (in our
  tested environment, re-trained MAE differed by at most 0.05 mmHg).

## 3. Figures and tables (`3_figures_tables/`)

| File | Output |
| --- | --- |
| `bland_altman.py` | Bland–Altman plots (recording-level, as in the companion article) |
| `advanced_bland_altman.py` | Bland–Altman plots of the 1D-CNN with repeated-measures limits of agreement and participant-resampled 95 % confidence bands (`figures/advanced_bland_altman_*.png`, `results/bland_altman_summary.csv`) |
| `generate_paper_plots.py` | Scatter plots, error histograms, calibration trajectory |
| `calculate_confidence_intervals.py` | Bootstrap 95 % confidence intervals for MAE, ME and SD |
| `calculate_per_subject_mae.py` | Per-participant MAE |
| `generate_stratification_table.py`, `plot_stratification_visuals.py` | Results by BP range and participant characteristics |
| `correlate_stability_error.py` | Centering stability vs. estimation error |
| `generate_model_advantage_plot.py` | Model comparison figure (values typed from the summary tables) |
| `split_manifest.py` | `results/split_manifest.csv`: fold, role (calibration / evaluated / excluded) and chronological position of every published recording; the 52 recordings excluded by the 10 mmHg analysis filter are listed with the reason and their motion MAD. Verified against the published per-recording results. Run this before `calibration_only_baseline.py`. |
| `calibration_only_baseline.py` | Predicts every evaluated recording with the cuff value of the participant's calibration recording and compares the model against it on the same recordings (same calibration recordings as the published results) |
| `participant_level_statistics.py` | Participant-weighted MAE/ME, confidence intervals resampling participants, repeated-measures Bland–Altman limits (Bland & Altman 2007) |

## 4. Device characterization (`4_device_characterization/`)

| File | Output |
| --- | --- |
| `timing_analysis.py` | Effective sampling rate, interval distribution, lost and duplicated packets (deviation from an ideal 5 ms grid; a lost packet shifts all later packets by 5 ms), late packets, repeated optical samples (`results/timing_per_recording.csv`) |
| `baseline_drift.py` | Zero-load baseline per taring session over the collection period, in codes, grams and nominal mmHg (`results/baseline_drift_*.csv`, `figures/baseline_drift.png`) |

## Licence

Code (`*.py`, `*.ipynb`, `*.sh`): MIT. Result tables and figures (`results/`, `figures/`)
and documentation: CC-BY-4.0. See [`LICENSE.md`](LICENSE.md). The dataset is not part of
this repository and is published under its own licence (https://doi.org/10.5281/zenodo.21490890).

## Citation

See [`CITATION.cff`](CITATION.cff).
