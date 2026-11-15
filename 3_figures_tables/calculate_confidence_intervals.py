import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import pandas as pd
import numpy as np
from sklearn.utils import resample
import os

def bootstrap_metric(data, metric_func, n_iterations=1000):
    """Calculate 95% CI using bootstrapping."""
    stats = []
    for _ in range(n_iterations):
        # Resample with replacement
        sample = resample(data)
        stats.append(metric_func(sample))
    
    # 2.5th and 97.5th percentiles
    lower = np.percentile(stats, 2.5)
    upper = np.percentile(stats, 97.5)
    return lower, upper

def calculate_cis_for_phase(file_path, phase_label):
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return

    df = pd.read_csv(file_path)
    print(f"\n{'='*20} {phase_label} (N={len(df)}) {'='*20}")

    for target in ['sys', 'dia']:
        target_col = f'target_{target}'
        pred_col = f'pred_{target}'
        
        errors = df[pred_col] - df[target_col]
        abs_errors = np.abs(errors)
        
        # 1. Mean Error (ME)
        me = np.mean(errors)
        sd = np.std(errors, ddof=1)
        n = len(df)
        me_ci_half = 1.96 * (sd / np.sqrt(n))
        me_lower, me_upper = me - me_ci_half, me + me_ci_half
        
        # 2. Mean Absolute Error (MAE) - Bootstrap
        mae = np.mean(abs_errors)
        mae_lower, mae_upper = bootstrap_metric(abs_errors, np.mean)
        
        # 3. Standard Deviation (SD) - Bootstrap
        sd_lower, sd_upper = bootstrap_metric(errors, lambda x: np.std(x, ddof=1))
        
        # Formatting for paper
        label = "Systolic" if target == 'sys' else "Diastolic"
        print(f"\n{label} Results:")
        print(f"  MAE: {mae:.2f} [95% CI: {mae_lower:.2f}, {mae_upper:.2f}]")
        print(f"  ME:  {me:+.2f} [95% CI: {me_lower:.2f}, {me_upper:.2f}]")
        print(f"  SD:  {sd:.2f} [95% CI: {sd_lower:.2f}, {sd_upper:.2f}]")
        
        # Full requested format line
        print(f"  Paper Format: {me:+.2f} [95% CI: {me_lower:.2f}, {me_upper:.2f}] ± {sd:.2f} [95% CI: {sd_lower:.2f}, {sd_upper:.2f}]")

if __name__ == "__main__":
    calculate_cis_for_phase(FOLD_RESULTS_DIR / 'user_training_oof_cnn_deflating_N1_K10_results.csv', 'RAMP-DOWN (Deflating)')
    calculate_cis_for_phase(FOLD_RESULTS_DIR / 'user_training_oof_cnn_inflating_N1_K10_results.csv', 'RAMP-UP (Inflating)')
