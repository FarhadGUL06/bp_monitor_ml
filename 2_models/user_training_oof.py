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
from signal_processing import preprocess_file_sqi, extract_pulse_features, START_P, END_P
from model_layouts import train_and_predict
from evaluation import calculate_clinical_metrics, format_metrics_row

warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = str(MEASUREMENTS_DIR)
RANDOM_SEED = 42
PRESSURE_BINS = np.linspace(40, 200, 17)

def filter_and_weight_train(df):
    """Refined training filtering with Fixed-Bin Density Weighting."""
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
    user_data = defaultdict(dict)
    print(f"Globally extracting pulses from {len(all_sigs)} files (PHASE={phase})...")
    for sig_path in all_sigs:
        if "Resting" not in sig_path: continue
        user_id = os.path.basename(sig_path).split('_')[0]
        ref_path = sig_path.replace(f"device_signals_{phase}", f"reference_labels_{phase}").replace("_sig.csv", "_ref.csv")
        if os.path.exists(ref_path) and preprocess_file_sqi(sig_path, ref_path):
            pulses = extract_pulse_features(sig_path, ref_path, phase)
            if pulses:
                user_data[user_id][sig_path] = pulses
    return user_data

def run_oof_pipeline(model_type='rf', phase='deflating', n_train_per_user=3, n_folds=5):
    user_data_cache = load_all_pulses_globally(phase)
    all_users = sorted([u for u, files in user_data_cache.items() if len(files) > n_train_per_user])
    print(f"Total users with enough files (> {n_train_per_user}): {len(all_users)}")

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    features = [
        'mean_p', 'norm_amp', 'pulse_width', 'red_amp', 'force_var', 'skew', 'kurtosis', 'auc', 'imbalance',
        'pressure_trend', 'systolic_rise_time', 'diastolic_decay_time', 'crest_time_ratio',
        'amp_pressure_ratio', 'vpg_max_slope', 'apg_b_a_ratio'
    ]
    
    all_fold_user_results = []
    random.seed(RANDOM_SEED)

    for fold_idx, (train_user_idx, test_user_idx) in enumerate(kf.split(all_users)):
        train_users = [all_users[i] for i in train_user_idx]
        test_users = [all_users[i] for i in test_user_idx]

        # 2. SELECTION FROM CACHE
        train_pulses = []
        for u in train_users:
            for f_path, pulses in user_data_cache[u].items():
                train_pulses.extend(pulses)

        bias_pulses, test_pulses = [], []
        for u in test_users:
            u_file_paths = sorted(list(user_data_cache[u].keys()))
            user_seed = int(u.replace('U', ''))
            user_rng = random.Random(user_seed)
            user_rng.shuffle(u_file_paths)
            for f in u_file_paths[:n_train_per_user]: bias_pulses.extend(user_data_cache[u][f])
            for f in u_file_paths[n_train_per_user:]: test_pulses.extend(user_data_cache[u][f])

        df_train_global = filter_and_weight_train(pd.DataFrame(train_pulses))
        df_bias_calc = filter_and_weight_test(pd.DataFrame(bias_pulses))
        df_test = filter_and_weight_test(pd.DataFrame(test_pulses))

        print(f"\n--- Fold {fold_idx + 1}/{n_folds} ---")
        print(f"  Users:  GlobalTrain={len(train_users):2d}, OOFTest={len(test_users):2d}")
        print(f"  Pulses: GlobalTrain={len(df_train_global):5d}, Calibration={len(df_bias_calc):4d}, Test={len(df_test):5d}")

        if df_train_global.empty or df_test.empty: 
            continue
            
        for target in ['target_sys', 'target_dia']:
            col_name = 'raw_p_sys' if 'sys' in target else 'raw_p_dia'
            predict_list = [df_test]
            if not df_bias_calc.empty: predict_list.append(df_bias_calc)
            preds_list = train_and_predict(model_type, df_train_global, predict_list, features, target)
            df_test[col_name] = preds_list[0]
            if not df_bias_calc.empty: df_bias_calc[col_name] = preds_list[1]

        if not df_bias_calc.empty:
            user_bias = df_bias_calc.groupby('user_id').agg({
                'raw_p_sys': 'mean', 'raw_p_dia': 'mean',
                'target_sys': 'first', 'target_dia': 'first'
            }).reset_index()
            user_bias['b_sys'] = user_bias['raw_p_sys'] - user_bias['target_sys']
            user_bias['b_dia'] = user_bias['raw_p_dia'] - user_bias['target_dia']
        else:
            user_bias = pd.DataFrame({'user_id': test_users, 'b_sys': 0.0, 'b_dia': 0.0})

        df_final = df_test.merge(user_bias[['user_id', 'b_sys', 'b_dia']], on='user_id', how='left')
        df_final['b_sys'].fillna(0, inplace=True); df_final['b_dia'].fillna(0, inplace=True)
        df_final['pred_sys'] = df_final['raw_p_sys'] - df_final['b_sys']
        df_final['pred_dia'] = df_final['raw_p_dia'] - df_final['b_dia']

        def weighted_avg(x): return np.average(x, weights=df_final.loc[x.index, 'weight'])

        file_results = df_final.groupby('file_id').agg({
            'user_id': 'first', 'target_sys': 'first', 'target_dia': 'first',
            'pred_sys': weighted_avg, 'pred_dia': weighted_avg
        })
        all_fold_user_results.append(file_results)

    if not all_fold_user_results: return
    final_df = pd.concat(all_fold_user_results)
    
    sys_m = calculate_clinical_metrics(final_df['pred_sys'], final_df['target_sys'])
    dia_m = calculate_clinical_metrics(final_df['pred_dia'], final_df['target_dia'])
    
    print(f"\n============================================================")
    print(f"   STAGE 3 OOF RESULTS (GLOBAL PRE-LOAD)")
    print(f"   PHASE: {phase.upper()} | MODEL: {model_type.upper()}")
    print(f"   N_CALIBRATION_FILES: {n_train_per_user} | FOLDS: {n_folds}")
    print(f"============================================================")
    summary_row = format_metrics_row(model_type, sys_m, dia_m)
    print(pd.DataFrame([summary_row]).to_string(index=False))
    print(f"============================================================")
    output_path = f"{FOLD_RESULTS_DIR}/user_training_oof_{model_type}_{phase}_N{n_train_per_user}_K{n_folds}_results.csv"
    final_df.to_csv(output_path)
    print(f"Detailed results saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='rf')
    parser.add_argument('--phase', type=str, default='deflating')
    parser.add_argument('--ntrain', type=int, default=3)
    parser.add_argument('--folds', type=int, default=5)
    args = parser.parse_args()
    run_oof_pipeline(model_type=args.model, phase=args.phase, n_train_per_user=args.ntrain, n_folds=args.folds)
