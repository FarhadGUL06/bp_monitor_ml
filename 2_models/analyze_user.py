import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import pandas as pd
import glob
import os
import re
import numpy as np
from evaluation import calculate_clinical_metrics

def analyze_user_only(csv_dir=FOLD_RESULTS_DIR):
    """
    Analyzes Hybrid Personalization results (Section 2) with full clinical metrics formatting.
    """
    all_files = glob.glob(os.path.join(csv_dir, "user_training_oof_*_results.csv"))
    rows = []

    if not all_files:
        print(f"No user training result files found in {csv_dir}")
        return

    print(f"Analyzing {len(all_files)} hybrid result files...")

    for f in all_files:
        # Pattern: user_training_oof_model_phase_NX_KY_results.csv
        match = re.search(r"user_training_oof_([^_]+)_([^_]+)_N(\d+)_K(\d+)_results", os.path.basename(f))
        if not match: continue
        
        model, phase, n, k = match.group(1), match.group(2), match.group(3), match.group(4)
        df = pd.read_csv(f)
        if df.empty: continue
        
        # Calculate clinical metrics
        sys_m = calculate_clinical_metrics(df['pred_sys'], df['target_sys'])
        dia_m = calculate_clinical_metrics(df['pred_dia'], df['target_dia'])

        rows.append({
            'Phase': phase,
            'K': int(k),
            'N': int(n),
            'Model': model.upper(),
            'Files': len(df),
            'Sys MAE': sys_m['MAE'],
            'Sys ME±SD': f"{sys_m['ME']:+.2f}±{sys_m['SD']:.2f}",
            'Sys <5/10/15': f"{sys_m['Within_5']:.0f}/{sys_m['Within_10']:.0f}/{sys_m['Within_15']:.0f}%",
            'Dia MAE': dia_m['MAE'],
            'Dia ME±SD': f"{dia_m['ME']:+.2f}±{dia_m['SD']:.2f}",
            'Dia <5/10/15': f"{dia_m['Within_5']:.0f}/{dia_m['Within_10']:.0f}/{dia_m['Within_15']:.0f}%"
        })

    df_res = pd.DataFrame(rows)
    df_res = df_res.sort_values(['K', 'Phase', 'N', 'Model'])
    
    # Sectioned by K-Folds
    for k in sorted(df_res['K'].unique()):
        print("\n" + "="*120)
        print(f"HYBRID CALIBRATION EXPERIMENT: {k}-FOLD CROSS-VALIDATION")
        print("="*120)
        
        for ph in ['deflating', 'inflating']:
            table_ph = df_res[(df_res['K'] == k) & (df_res['Phase'] == ph)]
            if table_ph.empty: continue
            
            print(f"\n[ PHASE: {ph.upper()} ]")
            
            # Sub-section by N (Calibration Pulses)
            for n in sorted(table_ph['N'].unique()):
                print(f"\n  > Calibration Pulses (N) = {n}")
                table_n = table_ph[table_ph['N'] == n]
                cols = ['Model', 'Files', 'Sys MAE', 'Sys ME±SD', 'Sys <5/10/15', 'Dia MAE', 'Dia ME±SD', 'Dia <5/10/15']
                print(table_n[cols].to_string(index=False))

    print("\n" + "="*120)
    print("Summary generated based on Out-Of-Fold (OOF) user-level predictions.")

if __name__ == "__main__":
    analyze_user_only(str(FOLD_RESULTS_DIR))
