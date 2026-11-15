"""
Recording-level split manifest for the personal-calibration experiment
(2_models/user_training_oof.py, K = 10 folds, N = 1 calibration recording).

Rebuilds, without training any model, exactly how user_training_oof.py assigns
recordings:
  1. a recording is used only if it passes signal_processing.preprocess_file_sqi
     (dataset criteria with the stricter 10 mmHg motion limit) and yields pulses;
  2. participants are split into K folds by sklearn KFold(shuffle=True, random_state=42);
  3. for each test participant, the recordings are sorted, shuffled with
     random.Random(participant number), and the first N become calibration recordings.

Output: results/split_manifest.csv with one row per published recording
(phase, participant, fold, role = calibration / evaluated / excluded, chronological
position). Recordings of the published dataset that the models do not use are listed
with role = excluded, the reason, and their mean absolute deviation from the pacing
ramp (motion_mad_mmHg).
The evaluated recordings are checked against the published per-recording results.
"""
import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import os
import glob
import random
import argparse
import pandas as pd
from sklearn.model_selection import KFold

import numpy as np
from signal_processing import (preprocess_file_sqi, extract_pulse_features, raw_to_mass, calculate_pressure,
                               get_longest_active_sequence, START_P, END_P)

RANDOM_SEED = 42  # same as user_training_oof.py


def motion_mad(sig_path, ref_path):
    """Mean absolute deviation (mmHg) from the pacing ramp inside the 45-180 mmHg window."""
    try:
        df, ref = pd.read_csv(sig_path), pd.read_csv(ref_path)
        tare = raw_to_mass(ref.p1_zero.iloc[0], ref.p2_zero.iloc[0], ref.p3_zero.iloc[0])
        p = np.array([calculate_pressure(a, b, c, tare) for a, b, c in zip(df.p1_raw, df.p2_raw, df.p3_raw)])
        s, e = get_longest_active_sequence(df)
        mask = (p[s:e] <= START_P) & (p[s:e] >= END_P)
        return float(np.mean(np.abs(df['pressure_deviation_target'].values[s:e][mask])))
    except Exception:
        return np.nan


def used_recordings(phase):
    """Recordings that user_training_oof.load_all_pulses_globally keeps, per participant,
    and the published recordings it drops (with the reason)."""
    sig_dir = MEASUREMENTS_DIR / f"device_signals_{phase}"
    users, excluded = {}, []
    for sig_path in sorted(glob.glob(str(sig_dir / "U*_sig.csv"))):
        if "Resting" not in sig_path:
            continue
        ref_path = sig_path.replace(f"device_signals_{phase}", f"reference_labels_{phase}").replace("_sig.csv", "_ref.csv")
        if not os.path.exists(ref_path):
            continue
        if not preprocess_file_sqi(sig_path, ref_path):
            mad = motion_mad(sig_path, ref_path)
            reason = ("analysis filter: motion (MAD > 10 mmHg)" if mad > 10.0
                      else "analysis filter: other signal-quality check")
            excluded.append((sig_path, reason, mad))
        elif not extract_pulse_features(sig_path, ref_path, phase):
            excluded.append((sig_path, "no usable pulses extracted", np.nan))
        else:
            users.setdefault(os.path.basename(sig_path).split('_')[0], []).append(sig_path)
    return users, excluded


def build_manifest(phase, n_calib, n_folds):
    users, excluded = used_recordings(phase)
    all_users = sorted(u for u, files in users.items() if len(files) > n_calib)
    for u, files in users.items():
        if u not in all_users:
            excluded += [(p, f"participant has <= {n_calib} usable recordings", np.nan) for p in files]
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    rows = []
    for fold_idx, (_, test_idx) in enumerate(kf.split(all_users)):
        for u in (all_users[i] for i in test_idx):
            chronological = sorted(os.path.basename(p) for p in users[u])  # file names start with date_time
            shuffled = sorted(users[u])
            random.Random(int(u.replace('U', ''))).shuffle(shuffled)
            for rank, p in enumerate(shuffled):
                name = os.path.basename(p)
                rows.append({
                    'phase': phase, 'user_id': u, 'fold': fold_idx + 1,
                    'file_id': name,
                    'role': 'calibration' if rank < n_calib else 'evaluated',
                    'chronological_position': chronological.index(name) + 1,
                    'recordings_of_participant': len(chronological),
                    'exclusion_reason': '', 'motion_mad_mmHg': np.nan,
                })
    for p, reason, mad in excluded:
        rows.append({'phase': phase, 'user_id': os.path.basename(p).split('_')[0], 'fold': np.nan,
                     'file_id': os.path.basename(p), 'role': 'excluded',
                     'chronological_position': np.nan, 'recordings_of_participant': np.nan,
                     'exclusion_reason': reason, 'motion_mad_mmHg': round(mad, 2) if mad == mad else np.nan})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ncalib', type=int, default=1)
    ap.add_argument('--folds', type=int, default=10)
    args = ap.parse_args()

    manifest = pd.concat([build_manifest(ph, args.ncalib, args.folds) for ph in ('deflating', 'inflating')])
    manifest = manifest.astype({'fold': 'Int64', 'chronological_position': 'Int64',
                                'recordings_of_participant': 'Int64'})
    out = RESULTS_DIR / 'split_manifest.csv'
    manifest.to_csv(out, index=False)

    print("=" * 72)
    print(f"SPLIT MANIFEST (N = {args.ncalib}, K = {args.folds})  ->  {out}")
    print("=" * 72)
    for phase, m in manifest.groupby('phase', sort=False):
        cal = m[m.role == 'calibration']
        ev = m[m.role == 'evaluated']
        exc = m[m.role == 'excluded']
        print(f"\n[{phase}] published recordings {len(m)}, used {len(cal) + len(ev)} "
              f"(calibration {len(cal)}, evaluated {len(ev)}), excluded {len(exc)}")
        for reason, n in exc.exclusion_reason.value_counts().items():
            print(f"  excluded: {reason}: {n}")
        print("  participants per fold:", m[m.role != 'excluded'].groupby('fold').user_id.nunique().tolist())
        pos = cal.chronological_position
        print(f"  calibration recording = chronologically first recording for "
              f"{(pos == 1).sum()} of {len(cal)} participants "
              f"(median position {pos.median():.0f} of median {cal.recordings_of_participant.median():.0f})")
        res_file = FOLD_RESULTS_DIR / f"user_training_oof_cnn_{phase}_N{args.ncalib}_K{args.folds}_results.csv"
        if res_file.exists():
            published = set(pd.read_csv(res_file).file_id)
            same = published == set(ev.file_id)
            print(f"  evaluated recordings identical to published results ({res_file.name}): {same}")


if __name__ == "__main__":
    main()
