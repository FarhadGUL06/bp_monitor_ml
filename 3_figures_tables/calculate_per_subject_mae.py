import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import pandas as pd
import numpy as np
import os

def run_per_subject_analysis():
    # Load Hybrid CNN N=1 results for both phases
    pred_files = {
        'Ramp-Down (Deflating)': FOLD_RESULTS_DIR / 'user_training_oof_cnn_deflating_N1_K10_results.csv',
        'Ramp-Up (Inflating)': FOLD_RESULTS_DIR / 'user_training_oof_cnn_inflating_N1_K10_results.csv'
    }
    
    print("="*60)
    print("PER-SUBJECT PERFORMANCE ANALYSIS (N=48 Subjects)")
    print("="*60)

    for phase_name, file_path in pred_files.items():
        if not os.path.exists(file_path):
            print(f"Error: {file_path} not found.")
            continue
            
        df = pd.read_csv(file_path)
        
        # 1. Calculate Absolute Error for each recording
        df['sys_ae'] = np.abs(df['target_sys'] - df['pred_sys'])
        df['dia_ae'] = np.abs(df['target_dia'] - df['pred_dia'])
        
        # 2. Group by User to find Subject-Level MAE
        user_mae = df.groupby('user_id').agg({
            'sys_ae': 'mean',
            'dia_ae': 'mean'
        }).reset_index()
        
        # 3. Calculate Mean and SD of the Subject-Level MAEs
        mean_subject_mae_sys = user_mae['sys_ae'].mean()
        std_subject_mae_sys = user_mae['sys_ae'].std(ddof=1)
        
        mean_subject_mae_dia = user_mae['dia_ae'].mean()
        std_subject_mae_dia = user_mae['dia_ae'].std(ddof=1)
        
        print(f"\n--- Phase: {phase_name} ---")
        print(f"Systolic:  {mean_subject_mae_sys:.2f} ± {std_subject_mae_sys:.2f} mmHg")
        print(f"Diastolic: {mean_subject_mae_dia:.2f} ± {std_subject_mae_dia:.2f} mmHg")
        
        # Optional: Identify "tough" users
        worst_user_sys = user_mae.loc[user_mae['sys_ae'].idxmax()]
        print(f"Max Subject MAE (Sys): {worst_user_sys['sys_ae']:.2f} mmHg (User: {worst_user_sys['user_id']})")

if __name__ == "__main__":
    run_per_subject_analysis()
