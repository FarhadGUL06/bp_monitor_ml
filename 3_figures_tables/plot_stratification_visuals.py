import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob

def get_hr_and_bp_ranges(phase):
    ref_dir = MEASUREMENTS_DIR / f"reference_labels_{phase}"
    ref_files = glob.glob(os.path.join(ref_dir, "*_ref.csv"))
    data = []
    for f in ref_files:
        try:
            df_ref = pd.read_csv(f)
            data.append({
                'file_id': df_ref['measure_file_name'].values[0],
                'hr': df_ref['cuff_hr'].values[0]
            })
        except: continue
    return pd.DataFrame(data)

def run_stratification_plotting():
    # 1. Setup and Load Data
    df_meta = pd.read_csv(METADATA_FILE)
    
    # We'll focus on Ramp-Up (Inflating) as it's the highlight of the paper
    phase = 'inflating'
    pred_path = FOLD_RESULTS_DIR / f'user_training_oof_cnn_{phase}_N1_K10_results.csv'
    df_pred = pd.read_csv(pred_path)
    
    # Merge
    df = pd.merge(df_pred, df_meta, on='user_id', how='left')
    df_hr = get_hr_and_bp_ranges(phase)
    df = pd.merge(df, df_hr, on='file_id', how='left')
    
    # Calculate Absolute Errors
    df['Sys_AE'] = np.abs(df['target_sys'] - df['pred_sys'])
    df['Dia_AE'] = np.abs(df['target_dia'] - df['pred_dia'])

    # Map labels for plotting
    df['Gender_Label'] = df['gender'].map({1: 'Men', 0: 'Women'})
    df['Skin_Tone_Label'] = df['skin_tone_1_6'].map({1: 'Type 1', 2: 'Type 2'})
    df['Finger_Size_Label'] = df['finger_size_mm'].apply(lambda x: 'Narrow (<15mm)' if x < 15 else 'Wide (>=15mm)')
    
    def get_sys_range(x):
        if x < 110: return 'Hypotensive'
        if x <= 130: return 'Normotensive'
        return 'Hypertensive'
    
    df['Sys_Range'] = df['target_sys'].apply(get_sys_range)

    # ---------------------------------------------------------
    # Plot A: Morphological Independence (Boxplots)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)
    sns.set_style("whitegrid")
    
    order_gender = ['Men', 'Women']
    order_skin = ['Type 1', 'Type 2']
    order_finger = ['Narrow (<15mm)', 'Wide (>=15mm)']

    # Subplot 1: Gender
    sns.boxplot(ax=axes[0], x='Gender_Label', y='Sys_AE', data=df, palette='Set2', order=order_gender, hue='Gender_Label', legend=False)
    for i, label in enumerate(order_gender):
        mae = df[df['Gender_Label'] == label]['Sys_AE'].mean()
        axes[0].text(i, df['Sys_AE'].max() * 0.95, f'MAE: {mae:.2f}', ha='center', fontsize=12, fontweight='bold', bbox=dict(facecolor='white', alpha=0.6))
    axes[0].set_title('Accuracy by Gender', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('', fontsize=12)
    axes[0].set_ylabel('Absolute Error - Systolic (mmHg)', fontsize=12)

    # Subplot 2: Skin Tone
    sns.boxplot(ax=axes[1], x='Skin_Tone_Label', y='Sys_AE', data=df, palette='Set2', order=order_skin, hue='Skin_Tone_Label', legend=False)
    for i, label in enumerate(order_skin):
        mae = df[df['Skin_Tone_Label'] == label]['Sys_AE'].mean()
        axes[1].text(i, df['Sys_AE'].max() * 0.95, f'MAE: {mae:.2f}', ha='center', fontsize=12, fontweight='bold', bbox=dict(facecolor='white', alpha=0.6))
    axes[1].set_title('Accuracy by Skin Tone', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Fitzpatrick Scale', fontsize=12)
    axes[1].set_ylabel('', fontsize=12)

    # Subplot 3: Finger Width
    sns.boxplot(ax=axes[2], x='Finger_Size_Label', y='Sys_AE', data=df, palette='Set2', order=order_finger, hue='Finger_Size_Label', legend=False)
    for i, label in enumerate(order_finger):
        mae = df[df['Finger_Size_Label'] == label]['Sys_AE'].mean()
        axes[2].text(i, df['Sys_AE'].max() * 0.95, f'MAE: {mae:.2f}', ha='center', fontsize=12, fontweight='bold', bbox=dict(facecolor='white', alpha=0.6))
    axes[2].set_title('Accuracy by Finger Width', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('', fontsize=12)
    axes[2].set_ylabel('', fontsize=12)

    plt.suptitle('Morphological Robustness Analysis (Hybrid CNN, Ramp-Up)', fontsize=18, y=1.02)
    plt.ylim(0, df['Sys_AE'].max() * 1.1) # Give room for annotations
    plt.tight_layout()
    
    plot_path_a = FIGURES_DIR / 'stratification_morphology_robustness.png'
    plt.savefig(plot_path_a, dpi=300, bbox_inches='tight')
    print(f"Saved Plot A to {plot_path_a}")

if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)
    run_stratification_plotting()
