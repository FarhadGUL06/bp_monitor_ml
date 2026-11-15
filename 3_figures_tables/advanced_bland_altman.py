import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

def advanced_bland_altman(target, pred, ax, title, color):
    """
    Creates an advanced Bland-Altman plot with:
    1. LoA with CI shaded areas
    2. Proportional Bias Test (Linear Regression)
    """
    target = np.asarray(target)
    pred = np.asarray(pred)
    
    means = (target + pred) / 2.0
    diffs = pred - target  # Error
    
    mean_bias = np.mean(diffs)
    std_diff = np.std(diffs, ddof=1)
    n = len(diffs)
    
    # Limits of Agreement (LoA)
    upper_loa = mean_bias + 1.96 * std_diff
    lower_loa = mean_bias - 1.96 * std_diff
    
    # Confidence Intervals for Bias and LoA (Standard Errors)
    # Ref: Bland & Altman 1999
    se_bias = np.sqrt(std_diff**2 / n)
    se_loa = np.sqrt(3 * std_diff**2 / n)
    
    ci_bias = 1.96 * se_bias
    ci_loa = 1.96 * se_loa

    # 1. Proportional Bias Test (Regression)
    slope, intercept, r_value, p_value, std_err = stats.linregress(means, diffs)
    
    # Plotting
    ax.scatter(means, diffs, alpha=0.4, color=color, s=25, label='Data Points')
    
    # Shaded CI for Mean Bias
    ax.axhspan(mean_bias - ci_bias, mean_bias + ci_bias, color='black', alpha=0.15)
    ax.axhline(mean_bias, color='black', linestyle='-', linewidth=2, label=f'Bias: {mean_bias:+.2f}')
    
    # Shaded CI for LoA
    ax.axhspan(upper_loa - ci_loa, upper_loa + ci_loa, color='red', alpha=0.1)
    ax.axhline(upper_loa, color='red', linestyle='--', linewidth=1.5, label=f'+1.96 SD: {upper_loa:.2f}')
    
    ax.axhspan(lower_loa - ci_loa, lower_loa + ci_loa, color='red', alpha=0.1)
    ax.axhline(lower_loa, color='red', linestyle='--', linewidth=1.5, label=f'-1.96 SD: {lower_loa:.2f}')
    
    # Regression Line (Proportional Bias)
    x_range = np.array([ax.get_xlim()[0], ax.get_xlim()[1]])
    ax.plot(x_range, intercept + slope * x_range, color='blue', linestyle=':', linewidth=2, 
            label=f'Reg: p={p_value:.3f}')

    # Visual Aids
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Mean of Reference and Predicted (mmHg)', fontsize=11)
    ax.set_ylabel('Error (Pred - Ref) (mmHg)', fontsize=11)
    ax.set_ylim([-30, 30])
    ax.set_xlim([40, 180])
    ax.legend(loc='upper right', fontsize=8, frameon=True)
    
    return p_value, r_value**2

def run_advanced_analysis():
    # Load Hybrid CNN N=1 results
    df_def = pd.read_csv(FOLD_RESULTS_DIR / 'user_training_oof_cnn_deflating_N1_K10_results.csv')
    df_inf = pd.read_csv(FOLD_RESULTS_DIR / 'user_training_oof_cnn_inflating_N1_K10_results.csv')
    
    phases = [('Deflating (Ramp-Down)', df_def), ('Inflating (Ramp-Up)', df_inf)]
    metrics = [('sys', 'Systolic'), ('dia', 'Diastolic')]
    
    results_summary = []

    for phase_name, df in phases:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.suptitle(f'Advanced Bland-Altman Analysis: {phase_name}\n(Hybrid CNN N=1)', fontsize=18, fontweight='bold')
        
        for i, (m_key, m_name) in enumerate(metrics):
            p_val, r2 = advanced_bland_altman(df[f'target_{m_key}'], df[f'pred_{m_key}'], 
                                             axes[i], f'{m_name} Accuracy', 
                                             color='#2c3e50' if m_key=='sys' else '#2980b9')
            
            results_summary.append({
                'Phase': phase_name,
                'Metric': m_name,
                'Prop_Bias_P': p_val,
                'R2': r2,
                'Status': 'PASS (No Bias)' if p_val > 0.05 else 'FAIL (Bias detected)'
            })

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        p_label = phase_name.split(' ')[0].lower()
        save_path = FIGURES_DIR / f'advanced_bland_altman_{p_label}.png'
        plt.savefig(save_path, dpi=300)
        print(f"Saved advanced BA plot to {save_path}")

    # Display results for proportional bias
    print("\n" + "="*60)
    print("PROPORTIONAL BIAS TEST RESULTS (Error ~ Magnitude)")
    print("="*60)
    df_res = pd.DataFrame(results_summary)
    print(df_res.to_string(index=False))
    print("="*60)
    print("Interpretation: p > 0.05 means your device is equally accurate at high AND low BP.")

if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)
    run_advanced_analysis()
