"""
Central paths for the blood-pressure estimation pipeline.

The dataset is NOT copied into this repository. Point the pipeline at your local copy
of the published dataset (https://doi.org/10.5281/zenodo.21490890) with the
environment variable BP_DATA_DIR, e.g.

    Windows (PowerShell):  $env:BP_DATA_DIR = "D:\\datasets\\bp_finger_press"
    Linux / macOS:         export BP_DATA_DIR=~/datasets/bp_finger_press

If BP_DATA_DIR is not set, the pipeline looks in ./data next to this file.

The dataset folder must contain the per-protocol folders
(device_signals_deflating, device_signals_inflating, reference_labels_deflating,
reference_labels_inflating), either directly or inside a "measurements" sub-folder,
plus the participant metadata file (metadata.csv or 02_metadata.csv).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = Path(os.environ.get("BP_DATA_DIR", ROOT / "data")).expanduser().resolve()
MEASUREMENTS_DIR = DATA_DIR / "measurements" if (DATA_DIR / "measurements").is_dir() else DATA_DIR
METADATA_FILE = next((DATA_DIR / n for n in ("metadata.csv", "02_metadata.csv") if (DATA_DIR / n).exists()),
                     DATA_DIR / "metadata.csv")

RESULTS_DIR = ROOT / "results"                  # summary tables
FOLD_RESULTS_DIR = RESULTS_DIR / "fold_results"  # per-fold / per-recording model outputs
FIGURES_DIR = ROOT / "figures"
for _d in (FOLD_RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    print(f"DATA_DIR         = {DATA_DIR}")
    print(f"MEASUREMENTS_DIR = {MEASUREMENTS_DIR}  (exists: {MEASUREMENTS_DIR.is_dir()})")
    print(f"METADATA_FILE    = {METADATA_FILE}  (exists: {METADATA_FILE.exists()})")
