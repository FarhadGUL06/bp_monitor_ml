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

def load_all_pulses_globally(phase):
    sig_dir = os.path.join(DATA_DIR, f"device_signals_{phase}")
    all_sigs = sorted(glob.glob(os.path.join(sig_dir, "U*_sig.csv")))
    user_data = defaultdict(list)
    print(f"Pre-loading pulses from {len(all_sigs)} files...")
    for sig_path in all_sigs:
        if "Resting" not in sig_path: continue
        ref_path = sig_path.replace(f"device_signals_{phase}", f"reference_labels_{phase}").replace("_sig.csv", "_ref.csv")
        if os.path.exists(ref_path) and preprocess_file_sqi(sig_path, ref_path):
            pulses = extract_pulse_features(sig_path, ref_path, phase)
            if pulses: user_data[os.path.basename(sig_path).split('_')[0]].extend(pulses)
    return user_data

def run_repeated_global_training(X, phase='deflating', repeats=5, selected_model=None):
    user_pulses_cache = load_all_pulses_globally(phase)
    all_users = sorted(list(user_pulses_cache.keys()))
    if X >= len(all_users): X = len(all_users) - 1
    
    features = [
        'mean_p', 'norm_amp', 'pulse_width', 'red_amp', 'force_var', 'skew', 'kurtosis', 'auc', 'imbalance',
        'pressure_trend', 'systolic_rise_time', 'diastolic_decay_time', 'crest_time_ratio',
        'amp_pressure_ratio', 'vpg_max_slope', 'apg_b_a_ratio'
    ]
    model_types = [selected_model] if selected_model else ['xgboost', 'rf', 'mlp', 'cnn']
    
    all_run_results = []
    
    for i in range(repeats):
        print(f"\n--- Run {i+1}/{repeats} (X={X}) ---")
        random.seed(RANDOM_SEED + i) # Shift seed per run
        train_users = random.sample(all_users, X)
        test_users = [u for u in all_users if u not in train_users]
        
        df_train = filter_and_weight_train(pd.DataFrame([p for u in train_users for p in user_pulses_cache[u]]))
        df_test = filter_and_weight_test(pd.DataFrame([p for u in test_users for p in user_pulses_cache[u]]))
        
        run_metrics = {'run': i + 1}
        for mtype in model_types:
            print(f"  Training {mtype.upper()}...")
            try:
                df_test['pred_sys'] = train_and_predict(mtype, df_train, [df_test], features, 'target_sys')[0]
                df_test['pred_dia'] = train_and_predict(mtype, df_train, [df_test], features, 'target_dia')[0]
                def weighted_avg(x): return np.average(x, weights=df_test.loc[x.index, 'weight'])
                file_results = df_test.groupby('file_id').agg({'target_sys': 'first', 'target_dia': 'first', 'pred_sys': weighted_avg, 'pred_dia': weighted_avg})
                
                sys_m = calculate_clinical_metrics(file_results['pred_sys'], file_results['target_sys'])
                dia_m = calculate_clinical_metrics(file_results['pred_dia'], file_results['target_dia'])
                
                for k, v in sys_m.items(): run_metrics[f'{mtype}_sys_{k}'] = v
                for k, v in dia_m.items(): run_metrics[f'{mtype}_dia_{k}'] = v
                
            except Exception as e: print(f"  Failed {mtype}: {e}")
        all_run_results.append(run_metrics)

    df_runs = pd.DataFrame(all_run_results)
    print(f"\n============================================================")
    print(f"   MONTE CARLO CROSS-VALIDATION SUMMARY")
    print(f"   PHASE: {phase.upper()} | TRAIN X: {X} | REPEATS: {repeats}")
    print(f"============================================================")
    summary = []
    for mtype in model_types:
        if f'{mtype}_sys_MAE' in df_runs.columns:
            sys_m_avg = {k: df_runs[f'{mtype}_sys_{k}'].mean() for k in ['MAE', 'ME', 'SD', 'Within_5', 'Within_10', 'Within_15']}
            dia_m_avg = {k: df_runs[f'{mtype}_dia_{k}'].mean() for k in ['MAE', 'ME', 'SD', 'Within_5', 'Within_10', 'Within_15']}
            summary.append(format_metrics_row(mtype, sys_m_avg, dia_m_avg))
            
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"============================================================")
    df_runs.to_csv(f"{FOLD_RESULTS_DIR}/global_training_X{X}_{phase}_repeated_results.csv", index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('X', type=int)
    parser.add_argument('--phase', type=str, default='deflating')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--model', type=str, default=None)
    args = parser.parse_args()
    run_repeated_global_training(args.X, phase=args.phase, repeats=args.repeats, selected_model=args.model)
