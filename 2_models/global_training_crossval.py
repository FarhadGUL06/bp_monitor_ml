import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import os
import glob
import pandas as pd
import numpy as np
import random
import warnings
import argparse
from collections import defaultdict
from sklearn.model_selection import KFold

# Import framework components
from signal_processing import preprocess_file_sqi, extract_pulse_features
from model_layouts import train_and_predict
from evaluation import calculate_clinical_metrics, format_metrics_row

warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = str(MEASUREMENTS_DIR)
RANDOM_SEED = 42
PRESSURE_BINS = np.linspace(40, 200, 17)

def filter_and_weight_train(df):
    if df.empty: return pd.DataFrame()
    df_c = df[(df['pulse_corr'] > 0.5) & (df['imbalance'] < 0.20)].copy()
    if not df_c.empty:
        df_c = df_c[(df_c['skew'] > -1.0) & (df_c['skew'] < 2.0)]
        df_c = df_c[(df_c['kurtosis'] > -1.0) & (df_c['kurtosis'] < 8.0)]
    if df_c.empty: return df_c
    def remove_file_outliers(group):
        med_w = group['pulse_width'].median()
        group = group[(group['pulse_width'] > med_w * 0.8) & (group['pulse_width'] < med_w * 1.2)]
        if group.empty: return group
        med_a = group['norm_amp'].median()
        std_a = group['norm_amp'].std()
        group = group[np.abs(group['norm_amp'] - med_a) < (2 * std_a + 1e-6)]
        return group
    df_c = df_c.groupby('file_id', group_keys=False).apply(remove_file_outliers).reset_index(drop=True)
    if df_c.empty: return df_c
    df_c['sqi_weight'] = df_c['pulse_corr'] / (df_c['imbalance'] + 0.01)
    counts, _ = np.histogram(df_c['mean_p'], bins=PRESSURE_BINS)
    bin_indices = np.clip(np.digitize(df_c['mean_p'], PRESSURE_BINS) - 1, 0, len(counts)-1)
    counts_per_sample = counts[bin_indices]
    df_c['density_weight'] = 1.0 / (counts_per_sample + 1)
    df_c['weight'] = df_c['sqi_weight'] * df_c['density_weight']
    df_c['weight'] /= (df_c['weight'].mean() + 1e-6)
    return df_c

def filter_and_weight_test(df):
    if df.empty: return pd.DataFrame()
    df_c = df[(df['pulse_corr'] > 0.4) & (df['imbalance'] < 0.25)].copy()
    if df_c.empty: return df_c
    df_c['weight'] = df_c['pulse_corr'] / (df_c['imbalance'] + 0.01)
    return df_c

def load_user_pulses(phase):
    sig_dir = os.path.join(DATA_DIR, f"device_signals_{phase}")
    all_sigs = sorted(glob.glob(os.path.join(sig_dir, "U*_sig.csv")))
    user_pulses = defaultdict(list)
    print(f"Gathering pulses from {len(all_sigs)} files (PHASE={phase})...")
    for sig_path in all_sigs:
        if "Resting" not in sig_path: continue
        ref_path = sig_path.replace(f"device_signals_{phase}", f"reference_labels_{phase}").replace("_sig.csv", "_ref.csv")
        if not os.path.exists(ref_path) or not preprocess_file_sqi(sig_path, ref_path): continue
        pulses = extract_pulse_features(sig_path, ref_path, phase)
        if pulses: user_pulses[os.path.basename(sig_path).split('_')[0]].extend(pulses)
    return user_pulses

def run_cv_training(n_folds=5, phase='deflating', selected_model=None):
    user_pulses = load_user_pulses(phase)
    all_users = sorted(list(user_pulses.keys()))
    if len(all_users) < n_folds: return
    
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    features = ['mean_p', 'norm_amp', 'pulse_width', 'red_amp', 'force_var', 'skew', 'kurtosis', 'auc', 'imbalance', 'pressure_trend', 'systolic_rise_time', 'diastolic_decay_time', 'crest_time_ratio', 'amp_pressure_ratio', 'vpg_max_slope', 'apg_b_a_ratio']
    model_types = [selected_model] if selected_model else ['xgboost', 'rf', 'mlp', 'cnn']
    
    all_fold_metrics = []
    all_file_predictions = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(all_users)):
        train_users = [all_users[i] for i in train_idx]
        test_users = [all_users[i] for i in test_idx]
        
        df_train = filter_and_weight_train(pd.DataFrame([p for u in train_users for p in user_pulses[u]]))
        df_test = filter_and_weight_test(pd.DataFrame([p for u in test_users for p in user_pulses[u]]))
        
        print(f"\n--- Fold {fold_idx + 1}/{n_folds} ---")
        print(f"  Users:  Train={len(train_users):2d}, Test={len(test_users):2d}")
        print(f"  Pulses: Train={len(df_train):5d}, Test={len(df_test):5d}")

        if df_train.empty or df_test.empty: continue
            
        fold_res = {'fold': fold_idx + 1}
        # To store file-level predictions for this fold
        fold_file_df = None

        for mtype in model_types:
            print(f"  Training {mtype.upper()}...")
            try:
                p_sys = train_and_predict(mtype, df_train, [df_test], features, 'target_sys')[0]
                p_dia = train_and_predict(mtype, df_train, [df_test], features, 'target_dia')[0]
                df_test[f'p_sys_{mtype}'] = p_sys
                df_test[f'p_dia_{mtype}'] = p_dia
                
                def weighted_avg(x): return np.average(x, weights=df_test.loc[x.index, 'weight'])
                file_agg = df_test.groupby('file_id').agg({
                    'user_id': 'first', 'target_sys': 'first', 'target_dia': 'first', 
                    f'p_sys_{mtype}': weighted_avg, f'p_dia_{mtype}': weighted_avg
                })
                
                # Metrics for summary
                sys_m = calculate_clinical_metrics(file_agg[f'p_sys_{mtype}'], file_agg['target_sys'])
                dia_m = calculate_clinical_metrics(file_agg[f'p_dia_{mtype}'], file_agg['target_dia'])
                for k, v in sys_m.items(): fold_res[f'{mtype}_sys_{k}'] = v
                for k, v in dia_m.items(): fold_res[f'{mtype}_dia_{k}'] = v
                
                # Merge into fold_file_df
                if fold_file_df is None: fold_file_df = file_agg
                else: fold_file_df = fold_file_df.join(file_agg[[f'p_sys_{mtype}', f'p_dia_{mtype}']])
                
            except Exception as e: print(f"  Failed {mtype}: {e}")
        
        all_fold_metrics.append(fold_res)
        if fold_file_df is not None: all_file_predictions.append(fold_file_df)
        
    # 1. Save Summary CSV
    df_summary = pd.DataFrame(all_fold_metrics)
    m_tag = selected_model.upper() if selected_model else "ALL"
    summary_path = f"{FOLD_RESULTS_DIR}/global_training_{m_tag}_{phase}_K{n_folds}_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    
    # 2. Save Detailed (User-level) CSV
    df_detailed = pd.concat(all_file_predictions)
    detailed_path = f"{FOLD_RESULTS_DIR}/global_training_{m_tag}_{phase}_K{n_folds}_detailed.csv"
    df_detailed.to_csv(detailed_path)
    
    print(f"\n============================================================")
    print(f"   CROSS-VALIDATION SUMMARY ({n_folds} FOLDS)")
    print(f"   PHASE: {phase.upper()} | TOTAL USERS: {len(all_users)}")
    print(f"============================================================")
    rows = []
    for mtype in model_types:
        if f'{mtype}_sys_MAE' in df_summary.columns:
            s_avg = {k: df_summary[f'{mtype}_sys_{k}'].mean() for k in ['MAE', 'ME', 'SD', 'Within_5', 'Within_10', 'Within_15']}
            d_avg = {k: df_summary[f'{mtype}_dia_{k}'].mean() for k in ['MAE', 'ME', 'SD', 'Within_5', 'Within_10', 'Within_15']}
            rows.append(format_metrics_row(mtype, s_avg, d_avg))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"============================================================")
    print(f"Detailed results saved to: {detailed_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--phase', type=str, default='deflating')
    parser.add_argument('--model', type=str, default=None)
    args = parser.parse_args()
    run_cv_training(n_folds=args.folds, phase=args.phase, selected_model=args.model)
