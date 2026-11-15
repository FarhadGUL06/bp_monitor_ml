import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def bland_altman_plot(data1, data2, ax, title, color_scatter, sd_limit=8.0):
    """
    Creates a single Bland-Altman plot on a given matplotlib axes.
    """
    data1 = np.asarray(data1)
    data2 = np.asarray(data2)
    mean = np.mean([data1, data2], axis=0)
    diff = data1 - data2                   # Error (Predicted - Target)
    md = np.mean(diff)                     # Mean Bias (ME)
    sd = np.std(diff, axis=0)              # Standard Deviation (SD)

    upper_loa = md + 1.96 * sd
    lower_loa = md - 1.96 * sd

    bias_label = f"Mean Bias: {md:+.1f}".replace('-', '\u2212')
    upper_label = f"+1.96 SD: {upper_loa:.1f}".replace('-', '\u2212')
    lower_label = f"\u22121.96 SD: {lower_loa:.1f}".replace('-', '\u2212')

    ax.scatter(mean, diff, alpha=0.5, color=color_scatter, edgecolors='none', s=40)
    ax.axhline(md, color='black', linestyle='-', linewidth=2, label=bias_label)
    ax.axhline(upper_loa, color='gray', linestyle='--', linewidth=1.5, label=upper_label)
    ax.axhline(lower_loa, color='gray', linestyle='--', linewidth=1.5, label=lower_label)
    
    # ISO limits (optional visual aid)
    ax.axhspan(-5.0, 5.0, color='green', alpha=0.05, label='ISO ME limits (\u00B15 mmHg)')

    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Mean of Predicted and Reference Pressure (mmHg)', fontsize=10)
    ax.set_ylabel('Difference (Predicted \u2212 Reference) (mmHg)', fontsize=10)
    ax.grid(True, alpha=0.3, linestyle=':')
    ax.legend(loc='upper right', fontsize=8)
    
    # Standardize axes to match typical clinical plots
    ax.set_ylim([-30, 30])
    ax.set_xlim([40, 180])

def generate_comparison_plot(phase, model, n_calib, k_folds=10):
    print(f"Generating Bland-Altman plots for Phase: {phase.upper()} | Model: {model.upper()} | N={n_calib}...")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Load Hybrid Results (Calibrated)
    hybrid_path = os.path.join(FOLD_RESULTS_DIR, f'user_training_oof_{model}_{phase}_N{n_calib}_K{k_folds}_results.csv')
    if not os.path.exists(hybrid_path):
        print(f"Error: Could not find hybrid results at {hybrid_path}")
        return
    df_h = pd.read_csv(hybrid_path)
    
    # 2. Load Global Results (Uncalibrated)
    global_path = os.path.join(FOLD_RESULTS_DIR, f'global_training_ALL_{phase}_K{k_folds}_detailed.csv')
    if not os.path.exists(global_path):
        print(f"Error: Could not find global results at {global_path}")
        return
    df_g = pd.read_csv(global_path)
    
    # We need to ensure we are comparing the exact same testing instances.
    df_merged = pd.merge(df_h, df_g[['file_id', f'p_sys_{model}', f'p_dia_{model}']], on='file_id', how='inner')
    
    print(f" -> Found {len(df_merged)} overlapping test files.")
    
    plot_dir = str(FIGURES_DIR)
    os.makedirs(plot_dir, exist_ok=True)

    # Ensure unicode minus is enabled for axes ticks
    plt.rcParams['axes.unicode_minus'] = True

    # ---------------------------------------------------------
    # Create Figure for SYSTOLIC
    # ---------------------------------------------------------
    fig_sys, axes_sys = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
    plt.subplots_adjust(wspace=0.2)
    fig_sys.suptitle(f'Bland\u2013Altman Agreement Analysis ({model.upper()}, {phase.capitalize()} Phase) \u2013 SYSTOLIC', fontsize=16, fontweight='bold', y=1.05)

    bland_altman_plot(df_merged[f'p_sys_{model}'], df_merged['target_sys'], axes_sys[0], 
                      title=f'Global {model.upper()} (Uncalibrated)', color_scatter='#e74c3c')
    
    bland_altman_plot(df_merged['pred_sys'], df_merged['target_sys'], axes_sys[1], 
                      title=f'Hybrid {model.upper()} (Calibrated N={n_calib})', color_scatter='#2ecc71')

    out_file_sys = os.path.join(plot_dir, f'bland_altman_{phase}_sys_best.png')
    fig_sys.savefig(out_file_sys, bbox_inches='tight')
    plt.close(fig_sys)
    print(f" -> Systolic plot saved to: {out_file_sys}")

    # ---------------------------------------------------------
    # Create Figure for DIASTOLIC
    # ---------------------------------------------------------
    fig_dia, axes_dia = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
    plt.subplots_adjust(wspace=0.2)
    fig_dia.suptitle(f'Bland\u2013Altman Agreement Analysis ({model.upper()}, {phase.capitalize()} Phase) \u2013 DIASTOLIC', fontsize=16, fontweight='bold', y=1.05)

    bland_altman_plot(df_merged[f'p_dia_{model}'], df_merged['target_dia'], axes_dia[0], 
                      title=f'Global {model.upper()} (Uncalibrated)', color_scatter='#3498db')
    
    bland_altman_plot(df_merged['pred_dia'], df_merged['target_dia'], axes_dia[1], 
                      title=f'Hybrid {model.upper()} (Calibrated N={n_calib})', color_scatter='#9b59b6')

    out_file_dia = os.path.join(plot_dir, f'bland_altman_{phase}_dia_best.png')
    fig_dia.savefig(out_file_dia, bbox_inches='tight')
    plt.close(fig_dia)
    print(f" -> Diastolic plot saved to: {out_file_dia}\n")

if __name__ == "__main__":
    # Best for Deflating: CNN, N=1
    generate_comparison_plot(phase='deflating', model='cnn', n_calib=1)
    
    # Best for Inflating: CNN, N=1
    generate_comparison_plot(phase='inflating', model='cnn', n_calib=1)
