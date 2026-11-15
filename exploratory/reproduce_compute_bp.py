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
from scipy.signal import find_peaks, butter, filtfilt, medfilt, resample
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
from scipy.stats import skew

# Optional: TensorFlow for CNN
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    HAS_TF = True
except ImportError:
    HAS_TF = False

warnings.filterwarnings('ignore')

# --- 1. CONFIGURATION & CONSTANTS ---
DATA_DIR = str(MEASUREMENTS_DIR)
FIXED_FS = 200.0
RANDOM_SEED = 42
PHASE = 'deflating'
START_P = 180.0
END_P = 45.0
PULSE_LEN = 128  # Fixed length for CNN waveform input

# ONE VARIABLE TO RULE THEM ALL
# To reproduce the notebook's 5.98 MAE, set this to 3.
# (Note: In the notebook, this corresponds to N_TRAIN_FILES=3)
N_TRAIN_PER_USER = 3

# Constants from PhysicsEngine / compute_bp.ipynb
FACTORY_OFFSETS = [3683.4, 4381.1, 4078.1]
FINGER_AREA_CM2 = 1.1
MMHG_CONVERSION = 0.735559

class Coeffs:
    W1_LIN = 0.1370887994; W2_LIN = 0.1382372818; W3_LIN = 0.1377575702
    CORR_A = 0.0000183484; CORR_B = 1.0026942718; CORR_C = -1.3031081802

# --- 2. PHYSICS & SIGNAL PROCESSING FUNCTIONS ---

def raw_to_mass(p1, p2, p3):
    """Step 1: Convert raw force sensor values to net mass in grams."""
    d1 = p1 - FACTORY_OFFSETS[0]; d2 = p2 - FACTORY_OFFSETS[1]; d3 = p3 - FACTORY_OFFSETS[2]
    raw_ridge = (Coeffs.W1_LIN * d1) + (Coeffs.W2_LIN * d2) + (Coeffs.W3_LIN * d3)
    mass = (Coeffs.CORR_A * (raw_ridge**2)) + (Coeffs.CORR_B * raw_ridge) + Coeffs.CORR_C
    return mass

def calculate_pressure(p1, p2, p3, tare_mass, area=FINGER_AREA_CM2):
    """Step 2: Calculate applied pressure in mmHg from mass and finger area."""
    net_mass = raw_to_mass(p1, p2, p3) - tare_mass
    if net_mass < 0: return 0.0
    return (net_mass / area) * MMHG_CONVERSION

def get_longest_active_sequence(df):
    """Step 3: Detect the measurement block (analysis_started == 1)."""
    is_active = df['analysis_started'].values
    padded = np.diff(np.concatenate(([0], is_active, [0])))
    starts = np.where(padded == 1)[0]
    ends = np.where(padded == -1)[0]
    if len(starts) == 0: return None, None
    lengths = ends - starts
    best_idx = np.argmax(lengths)
    return starts[best_idx], ends[best_idx]

def preprocess_file_sqi(sig_path, ref_path):
    """
    Step 4: File-level Signal Quality Index (SQI).
    Matches compute_dataset.ipynb SQI filter logic.
    """
    try:
        df_sig = pd.read_csv(sig_path)
        df_ref = pd.read_csv(ref_path)
        sys = df_ref['cuff_bp_sys'].iloc[0]
        dia = df_ref['cuff_bp_dia'].iloc[0]
        if sys > 200 or sys < 80: # Filter out unreasonable targets
            return False
        if dia > 120 or dia < 40: # Filter out unreasonable targets
            return False
        

        p_z = [df_ref['p1_zero'].iloc[0], df_ref['p2_zero'].iloc[0], df_ref['p3_zero'].iloc[0]]
        tare = raw_to_mass(*p_z)
        area = df_ref['used_finger_area'].iloc[0] if 'used_finger_area' in df_ref.columns else FINGER_AREA_CM2
        df_sig['p_mmHg'] = df_sig.apply(lambda r: calculate_pressure(r['p1_raw'], r['p2_raw'], r['p3_raw'], tare, area), axis=1)

        start_idx, end_idx = get_longest_active_sequence(df_sig)
        if start_idx is None: return False
        df_active = df_sig.iloc[start_idx:end_idx]

        mask_range = (df_active['p_mmHg'] <= START_P) & (df_active['p_mmHg'] >= END_P)
        if mask_range.sum() < (FIXED_FS * 5): return False

        p_final = df_active['p_mmHg'][mask_range].values
        ppg_final = df_active['ir'][mask_range].values
        target_dev = df_active['pressure_deviation_target'][mask_range].values if 'pressure_deviation_target' in df_active.columns else np.zeros(len(p_final))
        
        if np.mean(np.abs(target_dev)) > 15.0: return False
        
        p_smooth = medfilt(p_final, kernel_size=11)
        correlation = np.corrcoef(np.arange(len(p_smooth)), p_smooth)[0, 1]
        if correlation > -0.90: return False

        nyq = 0.5 * FIXED_FS
        b, a = butter(2, [0.5/nyq, 5.0/nyq], btype='band')
        ppg_filt = filtfilt(b, a, ppg_final)
        peaks, _ = find_peaks(ppg_filt, distance=FIXED_FS/2.5, prominence=np.std(ppg_filt)*0.15)
        if len(peaks) < 8: return False

        return True
    except:
        return False

def get_best_peaks(ir_filt, red_filt, fs):
    """Step 5: Cross-reference IR and RED peaks for robust heartbeat detection."""
    peaks_ir, _ = find_peaks(ir_filt, distance=fs/2.5, prominence=np.std(ir_filt)*0.2)
    peaks_red, _ = find_peaks(red_filt, distance=fs/2.5, prominence=np.std(red_filt)*0.2)
    return peaks_ir if len(peaks_ir) >= len(peaks_red) else peaks_red

# --- 3. DATA EXTRACTION & FEATURE ENGINEERING ---

def extract_features(file_list):
    """Step 6: Extract pulse-level features and waveforms."""
    pulse_data = []
    nyq = 0.5 * FIXED_FS
    b, a = butter(2, [0.5/nyq, 8.0/nyq], btype='band')
    b_lp, a_lp = butter(2, 0.5/nyq, btype='low')

    for sig_path in sorted(file_list):
        file_name = os.path.basename(sig_path)
        ref_path = sig_path.replace(f"device_signals_{PHASE}", f"reference_labels_{PHASE}").replace("_sig.csv", "_ref.csv")
        df_sig = pd.read_csv(sig_path)
        df_ref = pd.read_csv(ref_path)

        tare = raw_to_mass(df_ref['p1_zero'].iloc[0], df_ref['p2_zero'].iloc[0], df_ref['p3_zero'].iloc[0])
        area_val = df_ref['used_finger_area'].iloc[0] if 'used_finger_area' in df_ref.columns else FINGER_AREA_CM2
        user_id = df_ref['user_id'].iloc[0]

        df_active = df_sig[df_sig['analysis_started'] == 1].copy()
        if len(df_active) < 400: continue
        df_active['p_mmHg'] = df_active.apply(lambda r: calculate_pressure(r['p1_raw'], r['p2_raw'], r['p3_raw'], tare, area_val), axis=1)

        ir_filt = filtfilt(b, a, df_active['ir'].values)
        red_filt = filtfilt(b, a, df_active['red'].values)
        ir_dc = filtfilt(b_lp, a_lp, df_active['ir'].values)
        red_dc = filtfilt(b_lp, a_lp, df_active['red'].values)
        p_raws = df_active[['p1_raw', 'p2_raw', 'p3_raw']].values

        peaks = get_best_peaks(ir_filt, red_filt, FIXED_FS)

        for i in range(len(peaks)-1):
            s, e = peaks[i], peaks[i+1]
            if (e - s) < 10: continue
            seg_ir = ir_filt[s:e]
            seg_red = red_filt[s:e]
            pulse_corr = np.corrcoef(seg_ir, red_filt[s:e])[0, 1] if len(seg_ir) > 10 else 0

            # Normalize and resample waveform for CNN
            norm_wf = (seg_ir - np.min(seg_ir)) / (np.ptp(seg_ir) + 1e-6)
            resampled_wf = resample(norm_wf, PULSE_LEN)

            pulse_data.append({
                'user_id': user_id, 'file_id': file_name,
                'mean_p': np.mean(df_active['p_mmHg'].values[s:e]),
                'norm_amp': (np.ptp(seg_ir) / max(1.0, np.mean(ir_dc[s:e]))) * 1000,

                'pulse_width': (e - s),                   # Time info
                'red_amp': (np.ptp(seg_red) / max(1.0, np.mean(red_dc[s:e]))),    # Multi-wavelength
                'force_var': np.std(p_raws[s:e]),         # Contact info
                'skew': skew(seg_ir),                     # Shape info
                'auc': np.sum(seg_ir),                    # Energy info (replaced trapz)
                'pulse_corr': pulse_corr,
                'imbalance': np.mean(np.std(df_active[['p1_raw', 'p2_raw', 'p3_raw']].values[s:e], axis=1) /
                                        np.mean(df_active[['p1_raw', 'p2_raw', 'p3_raw']].values[s:e], axis=1)),
                'waveform': resampled_wf,
                'target_sys': df_ref['cuff_bp_sys'].iloc[0], 'target_dia': df_ref['cuff_bp_dia'].iloc[0]
            })

    return pd.DataFrame(pulse_data)

def filter_and_weight(df):
    """Step 7: Filter noisy pulses and calculate confidence weights."""
    df_c = df[(df['pulse_corr'] > 0.4) & (df['imbalance'] < 0.25)].copy()
    df_c['weight'] = df_c['pulse_corr'] / (df_c['imbalance'] + 0.01)
    return df_c

# --- 4. MODEL RUNNER WRAPPER ---

def run_model(df_train, df_test, features, target_col, model_name='xgboost'):
    """
    Step 8: Generic function to train and predict using different architectures.
    Supports: xgboost, rf, mlp, cnn
    """
    if model_name == 'xgboost':
        model = XGBRegressor(n_estimators=150, learning_rate=0.08, max_depth=5, random_state=42)
    elif model_name == 'rf':
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    elif model_name == 'mlp':
        model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    elif model_name == 'cnn':
        if not HAS_TF: raise ImportError("TensorFlow not found for CNN model.")
        
        # Build 1D-CNN Multi-input Model
        def build_cnn():
            inp_wf = layers.Input(shape=(PULSE_LEN, 1))
            inp_p = layers.Input(shape=(1,))
            x = layers.Conv1D(16, 5, activation='relu')(inp_wf)
            x = layers.MaxPooling1D(2)(x)
            x = layers.Conv1D(32, 3, activation='relu')(x)
            x = layers.MaxPooling1D(2)(x)
            x = layers.Flatten()(x)
            combined = layers.Concatenate()([x, inp_p])
            z = layers.Dense(32, activation='relu')(combined)
            out = layers.Dense(1)(z)
            m = models.Model(inputs=[inp_wf, inp_p], outputs=out)
            m.compile(optimizer='adam', loss='mae')
            return m
        
        # Format CNN inputs
        X_train_wf = np.expand_dims(np.stack(df_train['waveform'].values), -1)
        X_test_wf = np.expand_dims(np.stack(df_test['waveform'].values), -1)
        
        p_scaler = StandardScaler()
        X_train_p = p_scaler.fit_transform(df_train[['mean_p']])
        X_test_p = p_scaler.transform(df_test[['mean_p']])
        
        model = build_cnn()
        model.fit([X_train_wf, X_train_p], df_train[target_col], epochs=10, batch_size=64, verbose=0)
        return model.predict([X_train_wf, X_train_p], verbose=0).flatten(), model.predict([X_test_wf, X_test_p], verbose=0).flatten()

    # Standard Sklearn-style flow
    X_train, X_test = df_train[features], df_test[features]
    if model_name == 'mlp':
        scaler = StandardScaler(); X_train = scaler.fit_transform(X_train); X_test = scaler.transform(X_test)
        model.fit(X_train, df_train[target_col])
    else:
        model.fit(X_train, df_train[target_col], sample_weight=df_train['weight'])
    
    return model.predict(X_train), model.predict(X_test)

# --- 5. MAIN PIPELINE ---

def run_reproduction(model_type='xgboost'):
    """Step 9: Execute the complete end-to-end pipeline."""
    
    # 9.1 Data Gathering
    sig_dir = os.path.join(DATA_DIR, f"device_signals_{PHASE}")
    all_sigs = sorted(glob.glob(os.path.join(sig_dir, "U*_sig.csv")))
    user_map = defaultdict(list)
    for s in all_sigs:
        if "Resting" in s: user_map[os.path.basename(s).split('_')[0]].append(s)
            
    # 9.2 Deterministic Splitting
    train_list, test_list = [], []
    print(f"Performing split (N_TRAIN_PER_USER={N_TRAIN_PER_USER})...")
    for user_id in sorted(user_map.keys()):
        files = user_map[user_id]
        valid_files = []
        for f in files:
            ref_p = f.replace(f"device_signals_{PHASE}", f"reference_labels_{PHASE}").replace("_sig.csv", "_ref.csv")
            if os.path.exists(ref_p) and preprocess_file_sqi(f, ref_p): valid_files.append(f)
        
        # Deterministic Shuffle
        random.seed(RANDOM_SEED)
        random.shuffle(valid_files)
        
        # THE ONE VARIABLE LOGIC:
        # 1. Take the first N files as training pool
        u_train = valid_files[:N_TRAIN_PER_USER]
        # 2. Take everything else as test pool
        u_test = valid_files[N_TRAIN_PER_USER:]
        
        # 3. Sort training files alphabetically (matches notebook logic for calibration)
        train_list.extend(sorted(u_train))
        test_list.extend(u_test)
        
    print(f"Using Files: Train={len(train_list)}, Test={len(test_list)}")
    
    # 9.3 Feature Extraction
    df_train_all = extract_features(train_list)
    df_test_raw = extract_features(test_list)
    
    # 9.4 Pulse Filtering
    df_train = filter_and_weight(df_train_all)
    df_test = filter_and_weight(df_test_raw)
    print(f"Filtered Pulses: Train={len(df_train)}, Test={len(df_test)}")
    
    # 9.5 Training & Raw Predictions
    features = ['mean_p', 'norm_amp', 'pulse_width', 'red_amp', 'force_var', 'skew', 'auc']
    print(f"Training Global Model ({model_type.upper()})...")
    df_train['raw_p_sys'], df_test['raw_p_sys'] = run_model(df_train, df_test, features, 'target_sys', model_type)
    df_train['raw_p_dia'], df_test['raw_p_dia'] = run_model(df_train, df_test, features, 'target_dia', model_type)

    # 9.6 Calibration (Bias calculation from train files)
    user_bias = df_train.groupby('user_id').agg({
        'raw_p_sys': 'mean', 'raw_p_dia': 'mean',
        'target_sys': 'first', 'target_dia': 'first'
    }).reset_index()
    user_bias['b_sys'] = user_bias['raw_p_sys'] - user_bias['target_sys']
    user_bias['b_dia'] = user_bias['raw_p_dia'] - user_bias['target_dia']
    
    # 9.7 Final Evaluation
    df_final = df_test.merge(user_bias[['user_id', 'b_sys', 'b_dia']], on='user_id', how='left')
    df_final['b_sys'].fillna(0, inplace=True); df_final['b_dia'].fillna(0, inplace=True)
    df_final['pred_sys'] = df_final['raw_p_sys'] - df_final['b_sys']
    df_final['pred_dia'] = df_final['raw_p_dia'] - df_final['b_dia']

    def weighted_avg(x):
        return np.average(x, weights=df_final.loc[x.index, 'weight'])

    file_results = df_final.groupby('file_id').agg({
        'user_id': 'first', 'target_sys': 'first', 'target_dia': 'first',
        'pred_sys': weighted_avg, 'pred_dia': weighted_avg
    })
    file_results['err_sys'] = abs(file_results['pred_sys'] - file_results['target_sys'])
    file_results['err_dia'] = abs(file_results['pred_dia'] - file_results['target_dia'])

    user_results = file_results.groupby('user_id').agg({
        'err_sys': 'mean', 'err_dia': 'mean', 'user_id': 'count'
    }).rename(columns={'user_id': 'test_file_count'})

    print(f"\n============================================================")
    print(f"   MAE PER USER ON TEST FILES ONLY ({PHASE.upper()})")
    print(f"   MODEL: {model_type.upper()} | N_TRAIN: {N_TRAIN_PER_USER}")
    print(f"============================================================")
    print(user_results.to_string())
    print(f"------------------------------------------------------------")
    print(f"GLOBAL TEST MAE (Mean of Users):")
    print(f"Systolic:  {user_results['err_sys'].mean():.2f} mmHg")
    print(f"Diastolic: {user_results['err_dia'].mean():.2f} mmHg")
    print(f"============================================================")

if __name__ == "__main__":
    # Options: 'xgboost', 'rf', 'mlp', 'cnn'
    run_reproduction(model_type='xgboost')
