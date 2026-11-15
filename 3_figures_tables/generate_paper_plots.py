import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import r2_score
from scipy.stats import gaussian_kde

# Ensure plots dir exists
base_dir = os.path.dirname(os.path.abspath(__file__))
plot_dir = str(FIGURES_DIR)
csv_dir = str(FOLD_RESULTS_DIR)
os.makedirs(plot_dir, exist_ok=True)

def plot_scatter(phase='deflating', model='cnn', n_calib=1, k_folds=10):
    df_path = os.path.join(csv_dir, f'user_training_oof_{model}_{phase}_N{n_calib}_K{k_folds}_results.csv')
    if not os.path.exists(df_path): return
    df = pd.read_csv(df_path)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
    plt.subplots_adjust(wspace=0.2)
    fig.suptitle(f'Correlation Scatter Plot ({model.upper()}, {phase.capitalize()} Phase)', fontsize=16, fontweight='bold', y=1.02)

    for i, target_type in enumerate(['sys', 'dia']):
        ax = axes[i]
        target = df[f'target_{target_type}']
        pred = df[f'pred_{target_type}']
        
        # Calculate R^2
        r2 = r2_score(target, pred)
        
        # Scatter
        color = '#2ecc71' if target_type == 'sys' else '#9b59b6'
        ax.scatter(target, pred, alpha=0.6, color=color, edgecolors='white', s=60, linewidth=0.5)
        
        # Identity line
        min_val = min(target.min(), pred.min()) - 5
        max_val = max(target.max(), pred.max()) + 5
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, label=f'Identity Line (y=x)\n$R^2 = {r2:.3f}$')
        
        ax.set_title(f'{target_type.capitalize()}tolic Blood Pressure', fontsize=14, fontweight='bold')
        ax.set_xlabel('Reference BP (mmHg) [Cuff]', fontsize=12)
        ax.set_ylabel('Predicted BP (mmHg) [Device]', fontsize=12)
        ax.set_xlim([min_val, max_val])
        ax.set_ylim([min_val, max_val])
        ax.grid(True, alpha=0.3, linestyle=':')
        ax.legend(loc='upper left', fontsize=10)

    out_file = os.path.join(plot_dir, f'scatter_{phase}_{model}_N{n_calib}.png')
    plt.savefig(out_file, bbox_inches='tight')
    plt.close()
    print(f"Generated Scatter Plot: {out_file}")

def plot_histogram(phase='deflating', model='cnn', n_calib=1, k_folds=10):
    df_path = os.path.join(csv_dir, f'user_training_oof_{model}_{phase}_N{n_calib}_K{k_folds}_results.csv')
    if not os.path.exists(df_path): return
    df = pd.read_csv(df_path)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
    plt.subplots_adjust(wspace=0.2)
    fig.suptitle(f'Error Distribution ({model.upper()}, {phase.capitalize()} Phase)', fontsize=16, fontweight='bold', y=1.02)

    for i, target_type in enumerate(['sys', 'dia']):
        ax = axes[i]
        error = df[f'pred_{target_type}'] - df[f'target_{target_type}']
        
        color = '#2ecc71' if target_type == 'sys' else '#9b59b6'
        
        # Histogram
        ax.hist(error, bins=30, density=True, color=color, edgecolor='black', alpha=0.6)
        
        # KDE
        kde = gaussian_kde(error)
        x_vals = np.linspace(error.min(), error.max(), 200)
        ax.plot(x_vals, kde(x_vals), color='black', linewidth=2, label='KDE')
        
        # Mean and limits
        mean_err = error.mean()
        ax.axvline(mean_err, color='black', linestyle='--', linewidth=2, label=f'Mean Error: {mean_err:+.1f}')
        ax.axvspan(-5, 5, color='green', alpha=0.15, label='\u00B15 mmHg (AAMI ideal)')
        ax.axvspan(-10, 10, color='yellow', alpha=0.1, label='\u00B110 mmHg')
        ax.axvspan(-15, 15, color='red', alpha=0.05, label='\u00B115 mmHg')
        
        ax.set_title(f'{target_type.capitalize()}tolic Error', fontsize=14, fontweight='bold')
        ax.set_xlabel('Prediction Error (mmHg)', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_xlim([-30, 30])
        ax.grid(True, alpha=0.3, linestyle=':')
        ax.legend(loc='upper right', fontsize=10)

    out_file = os.path.join(plot_dir, f'histogram_{phase}_{model}_N{n_calib}.png')
    plt.savefig(out_file, bbox_inches='tight')
    plt.close()
    print(f"Generated Histogram Plot: {out_file}")

def plot_calibration_trajectory(k_folds=10):
    master_hybrid = str(RESULTS_DIR / 'master_hybrid_summary.csv')
    master_global = str(RESULTS_DIR / 'master_global_summary.csv')
    
    if not os.path.exists(master_hybrid) or not os.path.exists(master_global): 
        print("Master summary CSVs not found.")
        return
    
    df_h = pd.read_csv(master_hybrid)
    df_g = pd.read_csv(master_global)
    
    # Filter by K
    df_h = df_h[df_h['K'] == k_folds].copy()
    df_g = df_g[df_g['K'] == k_folds].copy()
    
    # Combined MAE
    df_h['Combined_MAE'] = (df_h['Sys_MAE'] + df_h['Dia_MAE']) / 2
    df_g['Combined_MAE'] = (df_g['Sys_MAE'] + df_g['Dia_MAE']) / 2
    
    # For global, N=0
    df_g['N'] = 0
    df_g['Type'] = 'Global'
    
    cols = ['Model', 'Phase', 'N', 'Combined_MAE']
    df_traj = pd.concat([df_g[cols], df_h[cols]], ignore_index=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
    fig.suptitle('Calibration Trajectory (N vs. Mean Absolute Error)', fontsize=16, fontweight='bold', y=1.02)
    plt.subplots_adjust(wspace=0.2)
    
    models = ['cnn', 'rf', 'xgboost', 'mlp']
    colors = {'cnn': '#e74c3c', 'mlp': '#3498db', 'rf': '#2ecc71', 'xgboost': '#9b59b6'}
    markers = {'cnn': 'o', 'mlp': 's', 'rf': '^', 'xgboost': 'D'}
    
    for i, phase in enumerate(['deflating', 'inflating']):
        ax = axes[i]
        df_p = df_traj[df_traj['Phase'] == phase]
        
        for m in models:
            df_m = df_p[df_p['Model'] == m].sort_values('N')
            if df_m.empty: continue
            ax.plot(df_m['N'], df_m['Combined_MAE'], color=colors[m], marker=markers[m], 
                    linewidth=2.5, markersize=8, label=m.upper())
            
        ax.set_title(f'{phase.capitalize()} Phase', fontsize=14, fontweight='bold')
        ax.set_xlabel('Number of Calibration Measurements (N)', fontsize=12)
        ax.set_ylabel('Combined MAE (Sys+Dia)/2 [mmHg]', fontsize=12)
        
        # Determine specific N values to set ticks
        n_vals = sorted(df_p['N'].unique())
        ax.set_xticks(n_vals)
        ax.grid(True, alpha=0.4, linestyle='--')
        ax.legend(fontsize=10)
        
    out_file = os.path.join(plot_dir, f'calibration_trajectory_K{k_folds}.png')
    plt.savefig(out_file, bbox_inches='tight')
    plt.close()
    print(f"Generated Calibration Trajectory Plot: {out_file}")

if __name__ == "__main__":
    # Generate for both phases for the best configuration (CNN, N=1)
    for phase in ['deflating', 'inflating']:
        plot_scatter(phase=phase, model='cnn', n_calib=1)
        plot_histogram(phase=phase, model='cnn', n_calib=1)
    
    # Generate overall trajectory
    plot_calibration_trajectory()
