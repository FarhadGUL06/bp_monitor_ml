import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import pandas as pd
import numpy as np
import os
import glob
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

def calculate_mad_combined(file_path):
    """Calculates Mean Absolute Deviation (Combined OX and OY)."""
    try:
        df = pd.read_csv(file_path)
        df_active = df[df['analysis_started'] == 1]
        if df_active.empty:
            return None
        
        ox = df_active['center_deviation_ox'].values
        oy = df_active['center_deviation_oy'].values
        combined_dist = np.sqrt(ox**2 + oy**2)
        return np.mean(combined_dist)
    except Exception:
        return None

def run_correlation_analysis():
    print("Step 1: Calculating CoP Stability (MAD) for all 1,274 recordings...")
    
    stability_data = []
    phases = ['deflating', 'inflating']
    for phase in phases:
        dir_path = MEASUREMENTS_DIR / f"device_signals_{phase}"
        files = glob.glob(os.path.join(dir_path, "*_sig.csv"))
        for f in files:
            mad = calculate_mad_combined(f)
            stability_data.append({
                'file_id': os.path.basename(f),
                'Combined_CoP_MAD_mm': mad
            })
    
    df_stability = pd.DataFrame(stability_data)
    
    print("Step 2: Loading Hybrid CNN N=1 predictions...")
    res_deflating = pd.read_csv(FOLD_RESULTS_DIR / 'user_training_oof_cnn_deflating_N1_K10_results.csv')
    res_inflating = pd.read_csv(FOLD_RESULTS_DIR / 'user_training_oof_cnn_inflating_N1_K10_results.csv')
    df_preds = pd.concat([res_deflating, res_inflating])
    
    # Calculate Absolute Errors
    df_preds['Absolute_Error_Systolic'] = np.abs(df_preds['target_sys'] - df_preds['pred_sys'])
    df_preds['Absolute_Error_Diastolic'] = np.abs(df_preds['target_dia'] - df_preds['pred_dia'])
    
    print("Step 3: Merging data...")
    df_final = pd.merge(df_stability, df_preds[['file_id', 'Absolute_Error_Systolic', 'Absolute_Error_Diastolic']], 
                        on='file_id', how='left')
    
    # Save the full table as requested
    df_final.to_csv(RESULTS_DIR / 'stability_vs_error_table.csv', index=False)
    print(f"Saved full table (1,274 rows) to results/stability_vs_error_table.csv")
    
    # Filter for correlation (only where we have predictions)
    df_corr = df_final.dropna(subset=['Absolute_Error_Systolic', 'Combined_CoP_MAD_mm'])
    print(f"Number of recordings used for correlation: {len(df_corr)}")

    # Step 4: Statistical Correlation
    print("\n--- Correlation Results ---")
    for metric in ['Systolic', 'Diastolic']:
        col = f'Absolute_Error_{metric}'
        r, p = stats.pearsonr(df_corr['Combined_CoP_MAD_mm'], df_corr[col])
        print(f"{metric}: r = {r:.4f}, p = {p:.4e}")

    # Step 5: Plotting
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.set_style("whitegrid")

    for i, metric in enumerate(['Systolic', 'Diastolic']):
        col = f'Absolute_Error_{metric}'
        sns.regplot(ax=axes[i], x='Combined_CoP_MAD_mm', y=col, data=df_corr, 
                    scatter_kws={'alpha':0.4, 's':10}, line_kws={'color':'red'})
        
        r, p = stats.pearsonr(df_corr['Combined_CoP_MAD_mm'], df_corr[col])
        axes[i].set_title(f'{metric} Error vs CoP Stability\n(r = {r:.3f}, p = {p:.2e})', fontsize=14)
        axes[i].set_xlabel('Combined CoP MAD (mm)', fontsize=12)
        axes[i].set_ylabel(f'Absolute {metric} Error (mmHg)', fontsize=12)

    plt.tight_layout()
    plot_path = FIGURES_DIR / 'cop_stability_vs_bp_error.png'
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    plt.savefig(plot_path, dpi=300)
    print(f"\nSaved correlation plot to {plot_path}")

if __name__ == "__main__":
    run_correlation_analysis()
