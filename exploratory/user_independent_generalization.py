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
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import layers, models

warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
DATA_DIR = str(MEASUREMENTS_DIR)
FIXED_FS = 200.0
RANDOM_SEED = 42
START_P = 180.0
END_P = 45.0
PHASE = 'deflating'
PULSE_LEN = 128  # Fixed length for CNN input

# Constants from PhysicsEngine
FACTORY_OFFSETS = [3683.4, 4381.1, 4078.1]
FINGER_AREA_CM2 = 1.1
MMHG_CONVERSION = 0.735559

class Coeffs:
    W1_LIN = 0.1370887994
    W2_LIN = 0.1382372818
    W3_LIN = 0.1377575702
    CORR_A = 0.0000183484
    CORR_B = 1.0026942718
    CORR_C = -1.3031081802

def raw_to_mass(p1, p2, p3):
    d1 = p1 - FACTORY_OFFSETS[0]
    d2 = p2 - FACTORY_OFFSETS[1]
    d3 = p3 - FACTORY_OFFSETS[2]
    raw_ridge = (Coeffs.W1_LIN * d1) + (Coeffs.W2_LIN * d2) + (Coeffs.W3_LIN * d3)
    mass = (Coeffs.CORR_A * (raw_ridge**2)) + (Coeffs.CORR_B * raw_ridge) + Coeffs.CORR_C
    return mass

def calculate_pressure(p1, p2, p3, tare_mass, area=FINGER_AREA_CM2):
    net_mass = raw_to_mass(p1, p2, p3) - tare_mass
    if net_mass < 0: return 0.0
    return (net_mass / area) * MMHG_CONVERSION

def get_best_peaks(ir_filt, red_filt, fs):
    peaks_ir, _ = find_peaks(ir_filt, distance=fs/2.5, prominence=np.std(ir_filt)*0.2)
    peaks_red, _ = find_peaks(red_filt, distance=fs/2.5, prominence=np.std(red_filt)*0.2)
    return peaks_ir if len(peaks_ir) >= len(peaks_red) else peaks_red

def load_user_data():
    """
    Loads and processes all valid recordings, grouping pulses by user.
    """
    sig_dir = os.path.join(DATA_DIR, f"device_signals_{PHASE}")
    all_sigs = sorted(glob.glob(os.path.join(sig_dir, "U*_sig.csv")))
    
    user_data = {} # user_id -> list of pulse dicts
    
    nyq = 0.5 * FIXED_FS
    b, a = butter(2, [0.5/nyq, 8.0/nyq], btype='band')
    b_lp, a_lp = butter(2, 0.5/nyq, btype='low')
    
    print(f"Loading data from {sig_dir}...")
    
    for sig_path in all_sigs:
        file_name = os.path.basename(sig_path)
        user_id = file_name.split('_')[0]
        
        ref_path = sig_path.replace(f"device_signals_{PHASE}", f"reference_labels_{PHASE}").replace("_sig.csv", "_ref.csv")
        if not os.path.exists(ref_path): continue
        
        try:
            df_sig = pd.read_csv(sig_path)
            df_ref = pd.read_csv(ref_path)
            
            # Physics
            p_z = [df_ref['p1_zero'].iloc[0], df_ref['p2_zero'].iloc[0], df_ref['p3_zero'].iloc[0]]
            tare = raw_to_mass(*p_z)
            area = df_ref['used_finger_area'].iloc[0] if 'used_finger_area' in df_ref.columns else FINGER_AREA_CM2
            
            # Only use Resting/Sitting samples
            if "Resting" not in sig_path: continue
            
            # Active Block detection
            is_active = df_sig['analysis_started'].values
            padded = np.diff(np.concatenate(([0], is_active, [0])))
            starts = np.where(padded == 1)[0]
            ends = np.where(padded == -1)[0]
            if len(starts) == 0: continue
            lengths = ends - starts
            best_idx = np.argmax(lengths)
            start_idx, end_idx = starts[best_idx], ends[best_idx]
            
            df_active = df_sig.iloc[start_idx:end_idx].copy()
            df_active['p_mmHg'] = df_active.apply(lambda r: calculate_pressure(r['p1_raw'], r['p2_raw'], r['p3_raw'], tare, area), axis=1)
            
            # Pressure Range Crop
            mask_range = (df_active['p_mmHg'] <= START_P) & (df_active['p_mmHg'] >= END_P)
            if mask_range.sum() < (FIXED_FS * 5): continue
            
            p_final = df_active['p_mmHg'][mask_range].values
            ir_final = df_active['ir'][mask_range].values
            red_final = df_active['red'][mask_range].values
            p1_raw = df_active['p1_raw'][mask_range].values
            p2_raw = df_active['p2_raw'][mask_range].values
            p3_raw = df_active['p3_raw'][mask_range].values
            
            # Filters
            ir_filt = filtfilt(b, a, ir_final)
            red_filt = filtfilt(b, a, red_final)
            ir_dc = filtfilt(b_lp, a_lp, ir_final)
            
            peaks = get_best_peaks(ir_filt, red_filt, FIXED_FS)
            if len(peaks) < 10: continue
            
            if user_id not in user_data:
                user_data[user_id] = []
                
            for i in range(len(peaks)-1):
                s, e = peaks[i], peaks[i+1]
                if (e - s) < 20: continue
                
                seg_ir = ir_filt[s:e]
                seg_red = red_filt[s:e]
                
                # SQI features
                pulse_corr = np.corrcoef(seg_ir, seg_red)[0, 1] if len(seg_ir) > 10 else 0
                raw_stack = np.stack([p1_raw[s:e], p2_raw[s:e], p3_raw[s:e]], axis=1)
                imbalance = np.mean(np.std(raw_stack, axis=1) / np.mean(raw_stack, axis=1))
                
                if pulse_corr < 0.4 or imbalance > 0.25: continue
                
                # Waveform for CNN
                pulse_wf = ir_filt[s:e]
                pulse_wf = (pulse_wf - np.min(pulse_wf)) / (np.ptp(pulse_wf) + 1e-6)
                pulse_wf_resampled = resample(pulse_wf, PULSE_LEN)
                
                user_data[user_id].append({
                    'mean_p': np.mean(p_final[s:e]),
                    'norm_amp': (np.ptp(ir_filt[s:e]) / max(1.0, np.mean(ir_dc[s:e]))) * 1000,
                    'waveform': pulse_wf_resampled,
                    'target_sys': df_ref['cuff_bp_sys'].iloc[0],
                    'target_dia': df_ref['cuff_bp_dia'].iloc[0],
                    'weight': pulse_corr / (imbalance + 0.01)
                })
        except Exception as ex:
            print(f"Error processing {file_name}: {ex}")
            
    return user_data

def build_cnn_model(input_shape):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(32, 3, activation='relu'),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 3, activation='relu'),
        layers.MaxPooling1D(2),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mae')
    return model

def run_experiment():
    user_data = load_user_data()
    all_users = sorted(list(user_data.keys()))
    print(f"Total users with valid data: {len(all_users)}")
    
    results = []
    
    # Training set sizes to test
    X_sizes = [10, 20, 30, 40]
    
    for X in X_sizes:
        if X >= len(all_users): continue
        
        print(f"\n--- Testing Train Size X = {X} ---")
        
        random.seed(RANDOM_SEED)
        train_users = random.sample(all_users, X)
        test_users = [u for u in all_users if u not in train_users]
        
        def get_xy(users):
            X_feats, X_wf, y_sys, y_dia, weights = [], [], [], [], []
            for u in users:
                for p in user_data[u]:
                    X_feats.append([p['mean_p'], p['norm_amp']])
                    X_wf.append(p['waveform'])
                    y_sys.append(p['target_sys'])
                    y_dia.append(p['target_dia'])
                    weights.append(p['weight'])
            return np.array(X_feats), np.expand_dims(np.array(X_wf), -1), np.array(y_sys), np.array(y_dia), np.array(weights)
            
        X_train_f, X_train_wf, y_train_sys, y_train_dia, w_train = get_xy(train_users)
        X_test_f, X_test_wf, y_test_sys, y_test_dia, w_test = get_xy(test_users)
        
        # Scaling
        scaler = StandardScaler()
        X_train_f_scaled = scaler.fit_transform(X_train_f)
        X_test_f_scaled = scaler.transform(X_test_f)
        
        model_metrics = {'X': X}
        
        # 1. Random Forest
        print("Training RF...")
        rf_sys = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=RANDOM_SEED)
        rf_dia = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=RANDOM_SEED)
        rf_sys.fit(X_train_f_scaled, y_train_sys, sample_weight=w_train)
        rf_dia.fit(X_train_f_scaled, y_train_dia, sample_weight=w_train)
        model_metrics['RF_Sys_MAE'] = mean_absolute_error(y_test_sys, rf_sys.predict(X_test_f_scaled))
        model_metrics['RF_Dia_MAE'] = mean_absolute_error(y_test_dia, rf_dia.predict(X_test_f_scaled))
        
        # 2. XGBoost
        print("Training XGB...")
        xgb_sys = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=RANDOM_SEED)
        xgb_dia = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=RANDOM_SEED)
        xgb_sys.fit(X_train_f_scaled, y_train_sys, sample_weight=w_train)
        xgb_dia.fit(X_train_f_scaled, y_train_dia, sample_weight=w_train)
        model_metrics['XGB_Sys_MAE'] = mean_absolute_error(y_test_sys, xgb_sys.predict(X_test_f_scaled))
        model_metrics['XGB_Dia_MAE'] = mean_absolute_error(y_test_dia, xgb_dia.predict(X_test_f_scaled))
        
        # 3. MLP
        print("Training MLP...")
        mlp_sys = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=RANDOM_SEED)
        mlp_dia = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=RANDOM_SEED)
        mlp_sys.fit(X_train_f_scaled, y_train_sys) # MLP doesn't take sample_weight in sklearn
        mlp_dia.fit(X_train_f_scaled, y_train_dia)
        model_metrics['MLP_Sys_MAE'] = mean_absolute_error(y_test_sys, mlp_sys.predict(X_test_f_scaled))
        model_metrics['MLP_Dia_MAE'] = mean_absolute_error(y_test_dia, mlp_dia.predict(X_test_f_scaled))
        
        # 4. 1D-CNN
        print("Training 1D-CNN (this may take a minute)...")
        # We also need to feed current pressure to CNN. Let's concatenate mean_p to flattened output.
        # For simplicity here, we use a multi-input model or just a plain CNN on waveform.
        # Given BP depends heavily on pressure, we use a simple functional model.
        
        def get_cnn_model():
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
            
            model = models.Model(inputs=[inp_wf, inp_p], outputs=out)
            model.compile(optimizer='adam', loss='mae')
            return model
            
        # Scale pressure for CNN
        p_scaler = StandardScaler()
        p_train = p_scaler.fit_transform(X_train_f[:, [0]])
        p_test = p_scaler.transform(X_test_f[:, [0]])
        
        cnn_sys = get_cnn_model()
        cnn_dia = get_cnn_model()
        
        cnn_sys.fit([X_train_wf, p_train], y_train_sys, epochs=10, batch_size=64, verbose=0)
        cnn_dia.fit([X_train_wf, p_train], y_train_dia, epochs=10, batch_size=64, verbose=0)
        
        model_metrics['CNN_Sys_MAE'] = mean_absolute_error(y_test_sys, cnn_sys.predict([X_test_wf, p_test], verbose=0))
        model_metrics['CNN_Dia_MAE'] = mean_absolute_error(y_test_dia, cnn_dia.predict([X_test_wf, p_test], verbose=0))
        
        results.append(model_metrics)
        
        print(f"Results for X={X}:")
        print(f"  RF  MAE: Sys {model_metrics['RF_Sys_MAE']:.2f}, Dia {model_metrics['RF_Dia_MAE']:.2f}")
        print(f"  XGB MAE: Sys {model_metrics['XGB_Sys_MAE']:.2f}, Dia {model_metrics['XGB_Dia_MAE']:.2f}")
        print(f"  MLP MAE: Sys {model_metrics['MLP_Sys_MAE']:.2f}, Dia {model_metrics['MLP_Dia_MAE']:.2f}")
        print(f"  CNN MAE: Sys {model_metrics['CNN_Sys_MAE']:.2f}, Dia {model_metrics['CNN_Dia_MAE']:.2f}")

    df_res = pd.DataFrame(results)
    df_res.to_csv(RESULTS_DIR / "user_independent_generalization_results.csv", index=False)
    print("\nFinal Results Summary:")
    print(df_res.to_string())

if __name__ == "__main__":
    run_experiment()
