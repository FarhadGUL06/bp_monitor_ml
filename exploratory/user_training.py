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

# Import our modular components
from signal_processing import preprocess_file_sqi, extract_pulse_features
from model_layouts import train_and_predict

warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = str(MEASUREMENTS_DIR)
RANDOM_SEED = 42

def filter_and_weight(df):
    """Applies pulse-level SQI filters and calculates sample weights."""
    if df.empty: 
        return pd.DataFrame()
    # Filter: Correlation > 0.4 and Imbalance < 0.25 (centered finger)
    df_c = df[(df['pulse_corr'] > 0.4) & (df['imbalance'] < 0.25)].copy()
    if df_c.empty:
        return pd.DataFrame(columns=df.columns.tolist() + ['weight'])
    # Weight: Cleaner signals have more influence
    df_c['weight'] = df_c['pulse_corr'] / (df_c['imbalance'] + 0.01)
    return df_c

def run_stage3_pipeline(model_type='xgboost', phase='deflating', n_train_per_user=3):
    """
    Executes the Stage 3 Personalization pipeline:
    1. Global model training on N files per user.
    2. Personalized bias calculation.
    3. Evaluation on all remaining files.
    """
    
    # 1. GATHER ALL RECORDINGS
    sig_dir = os.path.join(DATA_DIR, f"device_signals_{phase}")
    all_sigs = sorted(glob.glob(os.path.join(sig_dir, "U*_sig.csv")))
    
    if not all_sigs:
        print(f"Error: No signal files found in {sig_dir}")
        return

    user_map = defaultdict(list)
    for s in all_sigs:
        if "Resting" in s:
            user_map[os.path.basename(s).split('_')[0]].append(s)
            
    train_list, test_list = [], []
    
    # 2. PERFORM DETERMINISTIC SPLIT
    print(f"Performing Stage 3 split (N_TRAIN={n_train_per_user}, PHASE={phase})...")
    for user_id in sorted(user_map.keys()):
        files = user_map[user_id] 
        
        # Apply File-level SQI
        valid_files = []
        for f in files:
            ref_p = f.replace(f"device_signals_{phase}", f"reference_labels_{phase}").replace("_sig.csv", "_ref.csv")
            if os.path.exists(ref_p) and preprocess_file_sqi(f, ref_p):
                valid_files.append(f)
        
        # Deterministic Shuffle
        random.seed(RANDOM_SEED)
        random.shuffle(valid_files)
        
        # Partition into Train vs Rest
        u_train = valid_files[:n_train_per_user]
        u_test = valid_files[n_train_per_user:]
        
        # Sort train split alphabetically (matches notebook sorted(glob) behavior)
        train_list.extend(sorted(u_train))
        test_list.extend(u_test)
        
    print(f"Using Files: Train={len(train_list)}, Test={len(test_list)}")
    
    if not train_list:
        print("Error: No training files found after SQI filtering.")
        return

    # 3. EXTRACT FEATURES
    print("Extracting pulse features...")
    train_pulses, test_pulses = [], []
    for f in train_list:
        r = f.replace(f"device_signals_{phase}", f"reference_labels_{phase}").replace("_sig.csv", "_ref.csv")
        train_pulses.extend(extract_pulse_features(f, r, phase))
    for f in test_list:
        r = f.replace(f"device_signals_{phase}", f"reference_labels_{phase}").replace("_sig.csv", "_ref.csv")
        test_pulses.extend(extract_pulse_features(f, r, phase))
        
    df_train = filter_and_weight(pd.DataFrame(train_pulses))
    df_test = filter_and_weight(pd.DataFrame(test_pulses))
    print(f"Filtered Pulses: Train={len(df_train)}, Test={len(df_test)}")
    
    if df_train.empty:
        print("Error: No pulses left in training set after filtering.")
        return

    # 4. MODEL TRAINING & PREDICTION
    # Use 9 relevant features for training
    features = ['mean_p', 'norm_amp', 'pulse_width', 'red_amp', 'force_var', 'skew', 'kurtosis', 'auc', 'imbalance']
    
    print(f"Training Global Model ({model_type.upper()})...")
    df_train['raw_p_sys'], df_test['raw_p_sys'] = train_and_predict(model_type, df_train, df_test, features, 'target_sys')
    df_train['raw_p_dia'], df_test['raw_p_dia'] = train_and_predict(model_type, df_train, df_test, features, 'target_dia')

    # 5. PERSONALIZED CALIBRATION (Bias Calculation)
    # Calculate bias using errors on the training files
    user_bias = df_train.groupby('user_id').agg({
        'raw_p_sys': 'mean', 'raw_p_dia': 'mean',
        'target_sys': 'first', 'target_dia': 'first'
    }).reset_index()

    user_bias['b_sys'] = user_bias['raw_p_sys'] - user_bias['target_sys']
    user_bias['b_dia'] = user_bias['raw_p_dia'] - user_bias['target_dia']
    
    # 6. EVALUATION ON TEST SET
    df_final = df_test.merge(user_bias[['user_id', 'b_sys', 'b_dia']], on='user_id', how='left')
    df_final['b_sys'].fillna(0, inplace=True); df_final['b_dia'].fillna(0, inplace=True)
    
    # Apply bias correction
    df_final['pred_sys'] = df_final['raw_p_sys'] - df_final['b_sys']
    df_final['pred_dia'] = df_final['raw_p_dia'] - df_final['b_dia']

    # Aggregate pulses to file level using weighted average
    def weighted_avg(x):
        return np.average(x, weights=df_final.loc[x.index, 'weight'])

    file_results = df_final.groupby('file_id').agg({
        'user_id': 'first', 'target_sys': 'first', 'target_dia': 'first',
        'pred_sys': weighted_avg, 'pred_dia': weighted_avg
    })

    file_results['err_sys'] = abs(file_results['pred_sys'] - file_results['target_sys'])
    file_results['err_dia'] = abs(file_results['pred_dia'] - file_results['target_dia'])

    # Aggregate by user
    user_results = file_results.groupby('user_id').agg({
        'err_sys': 'mean', 'err_dia': 'mean', 'user_id': 'count'
    }).rename(columns={'user_id': 'test_file_count'})

    # 7. FINAL REPORT
    print(f"\n============================================================")
    print(f"   STAGE 3 RESULTS (GLOBAL MODEL + PERSONAL BIAS)")
    print(f"   PHASE: {phase.upper()} | MODEL: {model_type.upper()}")
    print(f"   N_TRAIN_FILES: {n_train_per_user}")
    print(f"============================================================")
    print(user_results.to_string())
    print(f"------------------------------------------------------------")
    print(f"GLOBAL TEST MAE (Mean of Users):")
    print(f"Systolic:  {user_results['err_sys'].mean():.2f} mmHg")
    print(f"Diastolic: {user_results['err_dia'].mean():.2f} mmHg")
    print(f"============================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run indiv calibration pipeline.')
    parser.add_argument('--model', type=str, default='xgboost', help='Model type: xgboost, rf, mlp, cnn')
    parser.add_argument('--phase', type=str, default='deflating', help='Phase: deflating, inflating')
    parser.add_argument('--ntrain', type=int, default=3, help='Number of training files per user')
    args = parser.parse_args()
    
    run_stage3_pipeline(model_type=args.model, phase=args.phase, n_train_per_user=args.ntrain)
