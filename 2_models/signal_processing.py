import os
import pandas as pd
import numpy as np
import random
from scipy.signal import find_peaks, butter, filtfilt, medfilt, resample
from scipy.stats import skew, kurtosis

# --- SHARED CONSTANTS ---
FIXED_FS = 200.0
FACTORY_OFFSETS = [3683.4, 4381.1, 4078.1]
FINGER_AREA_CM2 = 1.1  # nominal contact area (cm^2); value stored as used_finger_area in every label
MMHG_CONVERSION = 0.735559
START_P = 180.0
END_P = 45.0
PULSE_LEN = 128

class Coeffs:
    W1_LIN = 0.1370887994; W2_LIN = 0.1382372818; W3_LIN = 0.1377575702
    CORR_A = 0.0000183484; CORR_B = 1.0026942718; CORR_C = -1.3031081802

def raw_to_mass(p1, p2, p3):
    """Calibrated mass (g): Linear Ridge on offset-subtracted codes, then quadratic correction.
    Tare is subtracted afterwards (calculate_pressure), matching software/core/PhysicsEngine.py."""
    d1 = p1 - FACTORY_OFFSETS[0]; d2 = p2 - FACTORY_OFFSETS[1]; d3 = p3 - FACTORY_OFFSETS[2]
    raw_ridge = (Coeffs.W1_LIN * d1) + (Coeffs.W2_LIN * d2) + (Coeffs.W3_LIN * d3)
    return (Coeffs.CORR_A * (raw_ridge**2)) + (Coeffs.CORR_B * raw_ridge) + Coeffs.CORR_C

def calculate_pressure(p1, p2, p3, tare_mass, area=FINGER_AREA_CM2):
    """Calculates pressure in mmHg."""
    net_mass = raw_to_mass(p1, p2, p3) - tare_mass
    if net_mass < 0: return 0.0
    return (net_mass / area) * MMHG_CONVERSION

def get_longest_active_sequence(df):
    """Finds the active block where analysis_started == 1."""
    is_active = df['analysis_started'].values
    padded = np.diff(np.concatenate(([0], is_active, [0])))
    starts = np.where(padded == 1)[0]
    ends = np.where(padded == -1)[0]
    if len(starts) == 0: return None, None
    best_idx = np.argmax(ends - starts)
    return starts[best_idx], ends[best_idx]

def preprocess_file_sqi(sig_path, ref_path):
    """Exact SQI logic from compute_dataset.ipynb (Cell 13)."""
    try:
        df_sig = pd.read_csv(sig_path)
        df_ref = pd.read_csv(ref_path)
        
        # Label validation
        sys, dia = df_ref['cuff_bp_sys'].iloc[0], df_ref['cuff_bp_dia'].iloc[0]
        if sys > 200 or sys < 80 or dia > 120 or dia < 40: return False

        p_z = [df_ref['p1_zero'].iloc[0], df_ref['p2_zero'].iloc[0], df_ref['p3_zero'].iloc[0]]
        tare = raw_to_mass(*p_z)
        df_sig['p_mmHg'] = df_sig.apply(lambda r: calculate_pressure(r['p1_raw'], r['p2_raw'], r['p3_raw'], tare), axis=1)
        
        s, e = get_longest_active_sequence(df_sig)
        if s is None: return False
        df_active = df_sig.iloc[s:e]
        
        mask = (df_active['p_mmHg'] <= START_P) & (df_active['p_mmHg'] >= END_P)
        if mask.sum() < (FIXED_FS * 5): return False
        
        # Pressure Deviation Check
        if 'pressure_deviation_target' in df_active.columns:
            avg_dev = np.mean(np.abs(df_active['pressure_deviation_target'][mask].values))
            if avg_dev > 10.0: return False
        
        p_smooth = medfilt(df_active['p_mmHg'][mask].values, kernel_size=11)
        corr = np.corrcoef(np.arange(len(p_smooth)), p_smooth)[0, 1]
        
        # Check pressure trend direction based on phase
        is_deflating = "deflating" in sig_path.lower()
        if is_deflating:
            if corr > -0.90: return False
        else: # inflating
            if corr < 0.90: return False

        nyq = 0.5 * FIXED_FS
        b, a = butter(2, [0.5/nyq, 5.0/nyq], btype='band')
        ppg_filt = filtfilt(b, a, df_active['ir'][mask].values)
        peaks, _ = find_peaks(ppg_filt, distance=FIXED_FS/2.5, prominence=np.std(ppg_filt)*0.15)
        return len(peaks) >= 8
    except: return False

def get_best_peaks(ir_filt, red_filt, fs):
    """Exact Peak detection logic from compute_bp.ipynb."""
    p1, _ = find_peaks(ir_filt, distance=fs/2.5, prominence=np.std(ir_filt)*0.2)
    p2, _ = find_peaks(red_filt, distance=fs/2.5, prominence=np.std(red_filt)*0.2)
    return p1 if len(p1) >= len(p2) else p2

def extract_pulse_features(sig_path, ref_path, phase='deflating'):
    """Extracts base and raw morphological features for every pulse in a file."""
    df_sig = pd.read_csv(sig_path)
    df_ref = pd.read_csv(ref_path)
    tare = raw_to_mass(df_ref['p1_zero'].iloc[0], df_ref['p2_zero'].iloc[0], df_ref['p3_zero'].iloc[0])
    user_id = df_ref['user_id'].iloc[0]

    # FIX: Use get_longest_active_sequence for consistency with SQI logic
    s_idx, e_idx = get_longest_active_sequence(df_sig)
    if s_idx is None: return []
    
    df_active = df_sig.iloc[s_idx:e_idx].copy()
    if len(df_active) < 400: return []
    
    df_active['p_mmHg'] = df_active.apply(lambda r: calculate_pressure(r['p1_raw'], r['p2_raw'], r['p3_raw'], tare), axis=1)

    nyq = 0.5 * FIXED_FS
    b, a = butter(2, [0.5/nyq, 8.0/nyq], btype='band')
    b_lp, a_lp = butter(2, 0.5/nyq, btype='low')

    ir_filt = filtfilt(b, a, df_active['ir'].values)
    red_filt = filtfilt(b, a, df_active['red'].values)
    ir_dc = filtfilt(b_lp, a_lp, df_active['ir'].values)
    red_dc = filtfilt(b_lp, a_lp, df_active['red'].values)
    p_raws = df_active[['p1_raw', 'p2_raw', 'p3_raw']].values
    p_final = df_active['p_mmHg'].values
    
    peaks = get_best_peaks(ir_filt, red_filt, FIXED_FS)
    pulses = []

    for i in range(len(peaks)-1):
        s, e = peaks[i], peaks[i+1]
        if (e - s) < 10: continue
        
        seg_ir = ir_filt[s:e]
        seg_red = red_filt[s:e]
        m_dc_ir = max(1.0, np.mean(ir_dc[s:e]))
        m_dc_red = max(1.0, np.mean(red_dc[s:e]))
        n_amp_ir = (np.ptp(seg_ir) / m_dc_ir) * 1000
        n_amp_red = (np.ptp(seg_red) / m_dc_red)
        
        # New advanced features
        mean_p_val = np.mean(p_final[s:e])
        sys_peak_idx = np.argmax(seg_ir)
        pulse_len = len(seg_ir)
        sys_rise_time = sys_peak_idx
        dia_decay_time = pulse_len - sys_peak_idx
        
        # Derivatives
        vpg = np.diff(seg_ir)
        apg = np.diff(vpg)
        
        pulses.append({
            'user_id': user_id, 'file_id': os.path.basename(sig_path),
            'mean_p': mean_p_val,
            'norm_amp': n_amp_ir,
            'red_amp': n_amp_red,
            'pulse_width': pulse_len,
            'force_var': np.std(p_raws[s:e]),
            'skew': skew(seg_ir),
            'kurtosis': kurtosis(seg_ir),
            'auc': np.sum(seg_ir - np.min(seg_ir)),
            'pulse_corr': np.corrcoef(seg_ir, seg_red)[0, 1] if len(seg_ir) > 10 else 0,
            'imbalance': np.mean(np.std(p_raws[s:e], axis=1) / (np.mean(p_raws[s:e], axis=1) + 1e-6)),
            'pressure_trend': p_final[e-1] - p_final[s],
            'systolic_rise_time': sys_rise_time,
            'diastolic_decay_time': dia_decay_time,
            'crest_time_ratio': sys_rise_time / pulse_len,
            'amp_pressure_ratio': n_amp_ir / max(mean_p_val, 1.0),
            'vpg_max_slope': np.max(vpg) if len(vpg) > 0 else 0,
            'apg_b_a_ratio': abs(np.min(apg) / (np.max(apg) + 1e-6)) if len(apg) > 0 else 0,
            'waveform': resample((seg_ir - np.min(seg_ir))/(np.ptp(seg_ir)+1e-6), PULSE_LEN),
            'target_sys': df_ref['cuff_bp_sys'].iloc[0], 'target_dia': df_ref['cuff_bp_dia'].iloc[0]
        })
    return pulses
