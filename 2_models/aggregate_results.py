import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import os
import glob
import pandas as pd
import numpy as np
import re

def parse_filename(filename):
    """Extracts parameters from the filename."""
    # Pattern for user_training_oof_model_phase_NX_KY_results.csv
    match_oof = re.search(r"user_training_oof_([^_]+)_([^_]+)_N(\d+)_K(\d+)", filename)
    if match_oof:
        return {
            'Type': 'Hybrid',
            'Model': match_oof.group(1),
            'Phase': match_oof.group(2),
            'N': int(match_oof.group(3)),
            'K': int(match_oof.group(4))
        }
    
    # Pattern for global_training_MODEL_phase_KY_summary.csv
    match_global = re.search(r"global_training_([^_]+)_([^_]+)_K(\d+)_summary", filename)
    if match_global:
        return {
            'Type': 'Global',
            'Model': match_global.group(1), 
            'Phase': match_global.group(2),
            'N': 0,
            'K': int(match_global.group(3))
        }

    return None

def aggregate_all_results(csv_dir=FOLD_RESULTS_DIR):
    all_files = glob.glob(os.path.join(csv_dir, "*.csv"))
    summary_data = []

    print(f"Analyzing {len(all_files)} result files...")

    for f in all_files:
        params = parse_filename(os.path.basename(f))
        if not params: continue
        
        df = pd.read_csv(f)
        if df.empty: continue

        if params['Type'] == 'Hybrid':
            # file-level errors are in err_sys/err_dia
            # but we need to recalculate them if not present
            if 'err_sys' not in df.columns:
                df['err_sys'] = np.abs(df['pred_sys'] - df['target_sys'])
                df['err_dia'] = np.abs(df['pred_dia'] - df['target_dia'])
            
            error_sys = df['pred_sys'] - df['target_sys']
            error_dia = df['pred_dia'] - df['target_dia']
            
            res = {
                **params,
                'Sys_MAE': df['err_sys'].mean(),
                'Sys_ME': error_sys.mean(),
                'Sys_SD': error_sys.std(),
                'Sys_5': (df['err_sys'] <= 5).mean() * 100,
                'Dia_MAE': df['err_dia'].mean(),
                'Dia_ME': error_dia.mean(),
                'Dia_SD': error_dia.std(),
                'Dia_5': (df['err_dia'] <= 5).mean() * 100
            }
            summary_data.append(res)
        
        elif params['Type'] == 'Global':
            # Global CV file contains fold-level metrics for multiple models
            # Column names are like 'xgboost_sys_MAE'
            models = []
            for col in df.columns:
                if "_sys_MAE" in col:
                    models.append(col.replace("_sys_MAE", ""))
            
            for m in models:
                res = {
                    **params,
                    'Model': m,
                    'Sys_MAE': df[f'{m}_sys_MAE'].mean(),
                    'Sys_ME': df[f'{m}_sys_ME'].mean(),
                    'Sys_SD': df[f'{m}_sys_SD'].mean(),
                    'Sys_5': df[f'{m}_sys_Within_5'].mean(),
                    'Dia_MAE': df[f'{m}_dia_MAE'].mean(),
                    'Dia_ME': df[f'{m}_dia_ME'].mean(),
                    'Dia_SD': df[f'{m}_dia_SD'].mean(),
                    'Dia_5': df[f'{m}_dia_Within_5'].mean()
                }
                summary_data.append(res)

    if not summary_data:
        print("No valid results found to aggregate.")
        return

    df_sum = pd.DataFrame(summary_data)
    
    # Split and Save Master Summaries
    df_global = df_sum[df_sum['Type'] == 'Global']
    df_hybrid = df_sum[df_sum['Type'] == 'Hybrid']
    
    if not df_global.empty:
        df_global.to_csv(RESULTS_DIR / "master_global_summary.csv", index=False)
        print("Master Global summary saved to 'master_global_summary.csv'")
    
    if not df_hybrid.empty:
        df_hybrid.to_csv(RESULTS_DIR / "master_hybrid_summary.csv", index=False)
        print("Master Hybrid (User) summary saved to 'master_hybrid_summary.csv'")
    
    # Generate LaTeX-friendly tables
    print("\n" + "="*80)
    print("   EXPERIMENT SUMMARY (AVERAGED)")
    print("="*80)
    
    # Pivot for Section 2 (Hybrid Calibration Sensitivity)
    if 'Hybrid' in df_sum['Type'].values:
        print("\n[SECTION 2] Hybrid Calibration Sensitivity (K=5, Phase=deflating)")
        h_df = df_sum[(df_sum['Type'] == 'Hybrid') & (df_sum['K'] == 5) & (df_sum['Phase'] == 'deflating')]
        if not h_df.empty:
            pivot = h_df.pivot(index='N', columns='Model', values='Sys_MAE')
            print(pivot.to_string())
    
    # Pivot for Section 1 (Global Performance)
    if 'Global' in df_sum['Type'].values:
        print("\n[SECTION 1] Global Performance (K=10, Phase=deflating)")
        g_df = df_sum[(df_sum['Type'] == 'Global') & (df_sum['K'] == 10) & (df_sum['Phase'] == 'deflating')]
        if not g_df.empty:
            print(g_df[['Model', 'Sys_MAE', 'Sys_ME', 'Sys_SD', 'Sys_5']].to_string(index=False))

    print("\n" + "="*80)
    print("Summaries saved to 'master_global_summary.csv' and 'master_hybrid_summary.csv'")

if __name__ == "__main__":
    aggregate_all_results(FOLD_RESULTS_DIR)
