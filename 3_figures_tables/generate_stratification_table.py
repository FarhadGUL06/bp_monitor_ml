import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import pandas as pd
import numpy as np
import os
import glob

def get_hr_and_bp_ranges(phase):
    """Extract HR and reference BP for all valid recordings."""
    ref_dir = MEASUREMENTS_DIR / f"reference_labels_{phase}"
    ref_files = glob.glob(os.path.join(ref_dir, "*_ref.csv"))
    
    data = []
    for f in ref_files:
        try:
            df_ref = pd.read_csv(f)
            # We use cuff_hr as the reference Heart Rate
            data.append({
                'file_id': df_ref['measure_file_name'].values[0],
                'hr': df_ref['cuff_hr'].values[0],
                'ref_sys': df_ref['cuff_bp_sys'].values[0],
                'ref_dia': df_ref['cuff_bp_dia'].values[0]
            })
        except: continue
    return pd.DataFrame(data)

def calculate_group_stats(df, group_name, sub_group_label, phase):
    """Calculates MAE and ME ± SD for a specific subgroup."""
    if df.empty:
        return {
            'Phase': phase, 'Category': group_name, 'Subgroup': sub_group_label, 
            'N_Subjects': 0, 'N_Recordings': 0,
            'Sys_MAE': 0, 'Sys_ME_SD': "0 ± 0", 'Dia_MAE': 0, 'Dia_ME_SD': "0 ± 0"
        }
    
    # Counts
    n_subjects = df['user_id'].nunique()
    n_recordings = len(df)

    # Systolic
    sys_err = df['pred_sys'] - df['target_sys']
    sys_mae = np.mean(np.abs(sys_err))
    sys_me = np.mean(sys_err)
    sys_sd = np.std(sys_err, ddof=1)
    
    # Diastolic
    dia_err = df['pred_dia'] - df['target_dia']
    dia_mae = np.mean(np.abs(dia_err))
    dia_me = np.mean(dia_err)
    dia_sd = np.std(dia_err, ddof=1)
    
    return {
        'Phase': phase,
        'Category': group_name,
        'Subgroup': sub_group_label,
        'N_Subjects': n_subjects,
        'N_Recordings': n_recordings,
        'Sys_MAE': f"{sys_mae:.2f}",
        'Sys_ME_SD': f"{sys_me:+.2f} ± {sys_sd:.2f}",
        'Dia_MAE': f"{dia_mae:.2f}",
        'Dia_ME_SD': f"{dia_me:+.2f} ± {dia_sd:.2f}"
    }

def run_stratification():
    # 1. Load Metadata
    df_meta = pd.read_csv(METADATA_FILE)
    
    # 2. Load Predictions for both phases
    results = []
    phases = [('deflating', 'Ramp-Down'), ('inflating', 'Ramp-Up')]
    
    for p_key, p_name in phases:
        pred_path = FOLD_RESULTS_DIR / f'user_training_oof_cnn_{p_key}_N1_K10_results.csv'
        df_pred = pd.read_csv(pred_path)
        
        # Merge with Metadata
        df = pd.merge(df_pred, df_meta, on='user_id', how='left')
        
        # Merge with HR and Ref BP
        df_hr = get_hr_and_bp_ranges(p_key)
        df = pd.merge(df, df_hr, left_on='file_id', right_on='file_id', how='left')
        
        # --- Define Strata ---
        
        # A. Gender
        results.append(calculate_group_stats(df[df['gender'] == 1], 'Gender', 'Men', p_name))
        results.append(calculate_group_stats(df[df['gender'] == 0], 'Gender', 'Women', p_name))
        
        # B. Skin Tone
        results.append(calculate_group_stats(df[df['skin_tone_1_6'] == 1], 'Skin Tone', 'Fitzpatrick Type 1', p_name))
        results.append(calculate_group_stats(df[df['skin_tone_1_6'] == 2], 'Skin Tone', 'Fitzpatrick Type 2', p_name))
        
        # C. Finger Width
        results.append(calculate_group_stats(df[df['finger_size_mm'] < 15], 'Finger Width', 'Narrow (<15mm)', p_name))
        results.append(calculate_group_stats(df[df['finger_size_mm'] >= 15], 'Finger Width', 'Wide (>=15mm)', p_name))
        
        # D. Heart Rate
        results.append(calculate_group_stats(df[df['hr'] < 60], 'Heart Rate', 'Low (<60 bpm)', p_name))
        results.append(calculate_group_stats(df[(df['hr'] >= 60) & (df['hr'] <= 90)], 'Heart Rate', 'Normal (60-90 bpm)', p_name))
        results.append(calculate_group_stats(df[df['hr'] > 90], 'Heart Rate', 'High (>90 bpm)', p_name))
        
        # E. BP Target Ranges (Systolic)
        results.append(calculate_group_stats(df[df['target_sys'] < 110], 'Sys BP Range', 'Hypotensive (<110)', p_name))
        results.append(calculate_group_stats(df[(df['target_sys'] >= 110) & (df['target_sys'] <= 130)], 'Sys BP Range', 'Normotensive (110-130)', p_name))
        results.append(calculate_group_stats(df[df['target_sys'] > 130], 'Sys BP Range', 'Hypertensive (>130)', p_name))

        # F. BP Target Ranges (Diastolic)
        results.append(calculate_group_stats(df[df['target_dia'] < 60], 'Dia BP Range', 'Hypotensive (<60)', p_name))
        results.append(calculate_group_stats(df[(df['target_dia'] >= 60) & (df['target_dia'] <= 85)], 'Dia BP Range', 'Normotensive (60-85)', p_name))
        results.append(calculate_group_stats(df[df['target_dia'] > 85], 'Dia BP Range', 'Hypertensive (>85)', p_name))

    # Save to CSV
    df_master = pd.DataFrame(results)
    df_master.to_csv(RESULTS_DIR / 'master_stratification_table.csv', index=False)
    print("Master Stratification Table saved to results/master_stratification_table.csv")
    
    # Generate LaTeX Table
    print("\n" + "="*80)
    print("LATEX SOURCE CODE FOR PUBLICATION (booktabs required)")
    print("="*80)
    print("\\begin{table*}[htbp]")
    print("    \\centering")
    print("    \\caption{Subgroup Analysis of BP Estimation Accuracy (Hybrid 1D-CNN, $N=1$). Metrics presented are Mean Absolute Error (MAE) and Mean Error $\\pm$ Standard Deviation (ME $\\pm$ SD).}")
    print("    \\label{tab:stratification}")
    print("    \\resizebox{\\textwidth}{!}{")
    print("    \\begin{tabular}{@{}llcc | cc | cc@{}}")
    print("        \\toprule")
    print("        \\multirow{2}{*}{\\textbf{Category}} & \\multirow{2}{*}{\\textbf{Subgroup}} & \\multirow{2}{*}{\\textbf{Subjects}} & \\multirow{2}{*}{\\textbf{Recs}} & \\multicolumn{2}{c|}{\\textbf{Ramp-Down (Deflating)}} & \\multicolumn{2}{c}{\\textbf{Ramp-Up (Inflating)}} \\\\ \\cmidrule(l){5-8}")
    print("        & & & & \\textbf{Sys MAE} / ME $\\pm$ SD & \\textbf{Dia MAE} / ME $\\pm$ SD & \\textbf{Sys MAE} / ME $\\pm$ SD & \\textbf{Dia MAE} / ME $\\pm$ SD \\\\ \\midrule")

    current_cat = ""
    for category in df_master['Category'].unique():
        cat_data_ru = df_master[(df_master['Category'] == category) & (df_master['Phase'] == 'Ramp-Up')]
        cat_data_rd = df_master[(df_master['Category'] == category) & (df_master['Phase'] == 'Ramp-Down')]
        
        # Print Category Header if it's new
        print(f"        \\textbf{{{category}}} & & & & & & & \\\\")
        
        for subgroup in cat_data_ru['Subgroup'].unique():
            row_ru = cat_data_ru[cat_data_ru['Subgroup'] == subgroup].iloc[0]
            row_rd = cat_data_rd[cat_data_rd['Subgroup'] == subgroup].iloc[0]
            
            # Format row
            n_sub = row_ru['N_Subjects']
            n_rec = row_ru['N_Recordings']
            sys_rd = f"{row_rd['Sys_MAE']} / {row_rd['Sys_ME_SD']}"
            dia_rd = f"{row_rd['Dia_MAE']} / {row_rd['Dia_ME_SD']}"
            sys_ru = f"{row_ru['Sys_MAE']} / {row_ru['Sys_ME_SD']}"
            dia_ru = f"{row_ru['Dia_MAE']} / {row_ru['Dia_ME_SD']}"
            
            print(f"        ~ & {subgroup} & {n_sub} & {n_rec} & {sys_rd} & {dia_rd} & {sys_ru} & {dia_ru} \\\\")
        
        print("        \\midrule")

    print("        \\bottomrule")
    print("    \\end{tabular}")
    print("    }")
    print("\\end{table*}")

if __name__ == "__main__":
    run_stratification()
