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

def augment_physiological_data(df, augmentation_factor=1.0):
    if df.empty or augmentation_factor <= 0: return df
    synthetic_pulses = []
    features_to_mix = [
        'mean_p', 'norm_amp', 'pulse_width', 'red_amp', 'force_var', 
        'skew', 'kurtosis', 'auc', 'imbalance', 'systolic_rise_time', 
        'diastolic_decay_time', 'crest_time_ratio', 'amp_pressure_ratio', 
        'vpg_max_slope', 'apg_b_a_ratio'
    ]
    for file_id, group in df.groupby('file_id'):
        if len(group) < 2: continue
        group = group.sort_values('mean_p').reset_index(drop=True)
        for i in range(len(group) - 1):
            if random.random() > augmentation_factor: continue
            p1 = group.iloc[i]; p2 = group.iloc[i+1]
            if abs(p1['mean_p'] - p2['mean_p']) < 5.0:
                mix = random.uniform(0.2, 0.8)
                synth = p1.copy()
                for feat in features_to_mix: synth[feat] = p1[feat] * mix + p2[feat] * (1.0 - mix)
                synth['target_sys'] = p1['target_sys']; synth['target_dia'] = p1['target_dia']
                synth['waveform'] = p1['waveform'] * mix + p2['waveform'] * (1.0 - mix)
                synthetic_pulses.append(synth)
    if not synthetic_pulses: return df
    df_aug = pd.concat([df, pd.DataFrame(synthetic_pulses)], ignore_index=True)
    print(f"  Augmentation: Added {len(synthetic_pulses)} Intra-File pulses (+{len(synthetic_pulses)/len(df)*100:.1f}%)")
    return df_aug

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

def run_augmented_training(X, phase='deflating', aug_factor=1.0, model_type='xgboost'):
    user_pulses_cache = load_all_pulses_globally(phase)
    all_users = sorted(list(user_pulses_cache.keys()))
    if X >= len(all_users): X = len(all_users) - 1
    
    random.seed(RANDOM_SEED)
    train_users = random.sample(all_users, X)
    test_users = [u for u in all_users if u not in train_users]
    
    df_train_raw = pd.DataFrame([p for u in train_users for p in user_pulses_cache[u]])
    df_test = filter_and_weight_test(pd.DataFrame([p for u in test_users for p in user_pulses_cache[u]]))
    df_train_filtered = filter_and_weight_train(df_train_raw)
    df_train_aug = augment_physiological_data(df_train_filtered, augmentation_factor=aug_factor)
    
    features = [
        'mean_p', 'norm_amp', 'pulse_width', 'red_amp', 'force_var', 'skew', 'kurtosis', 'auc', 'imbalance',
        'pressure_trend', 'systolic_rise_time', 'diastolic_decay_time', 'crest_time_ratio',
        'amp_pressure_ratio', 'vpg_max_slope', 'apg_b_a_ratio'
    ]
    
    print(f"\nComparing {model_type.upper()} Performance:")
    results = []

    for label, train_df in [("Standard", df_train_filtered), ("Augmented", df_train_aug)]:
        print(f"  Training {label} model...")
        df_test_copy = df_test.copy()
        df_test_copy['pred_sys'] = train_and_predict(model_type, train_df, [df_test_copy], features, 'target_sys')[0]
        df_test_copy['pred_dia'] = train_and_predict(model_type, train_df, [df_test_copy], features, 'target_dia')[0]
        
        def weighted_avg(x): return np.average(x, weights=df_test_copy.loc[x.index, 'weight'])
        file_res = df_test_copy.groupby('file_id').agg({'target_sys': 'first', 'target_dia': 'first', 'pred_sys': weighted_avg, 'pred_dia': weighted_avg})
        
        sys_m = calculate_clinical_metrics(file_res['pred_sys'], file_res['target_sys'])
        dia_m = calculate_clinical_metrics(file_res['pred_dia'], file_res['target_dia'])
        
        row = format_metrics_row(label, sys_m, dia_m)
        row['N_Pulses'] = len(train_df)
        results.append(row)

    print(f"\n============================================================")
    print(f"   AUGMENTATION EXPERIMENT RESULTS (FIXED)")
    print(f"   PHASE: {phase.upper()} | TRAIN X: {X} | AUG FACTOR: {aug_factor}")
    print(f"============================================================")
    print(pd.DataFrame(results).to_string(index=False))
    print(f"============================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('X', type=int)
    parser.add_argument('--phase', type=str, default='deflating')
    parser.add_argument('--aug', type=float, default=1.0)
    parser.add_argument('--model', type=str, default='xgboost')
    args = parser.parse_args()
    run_augmented_training(args.X, phase=args.phase, aug_factor=args.aug, model_type=args.model)
