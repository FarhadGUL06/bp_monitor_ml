import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import pandas as pd
import glob
import os
import re

def analyze_global_only(csv_dir=FOLD_RESULTS_DIR):
    """
    Analyzes only the Global Training results with full clinical metrics formatting.
    """
    all_files = glob.glob(os.path.join(csv_dir, "global_training_*_summary.csv"))
    rows = []

    if not all_files:
        print(f"No global summary files found in {csv_dir}")
        return

    for f in all_files:
        match = re.search(r"global_training_([^_]+)_([^_]+)_K(\d+)_summary", os.path.basename(f))
        if not match: continue
        
        model_group, phase, k = match.group(1), match.group(2), match.group(3)
        df = pd.read_csv(f)
        k_int = int(k)
        
        # Load detailed file to get file/user counts
        detailed_f = f.replace("_summary.csv", "_detailed.csv")
        n_files, n_users = 0, 0
        if os.path.exists(detailed_f):
            df_det = pd.read_csv(detailed_f)
            n_files = len(df_det)
            if 'user_id' in df_det.columns:
                n_users = df_det['user_id'].nunique()
        
        avg_test_files = n_files / k_int if k_int > 0 else 0
        avg_train_files = n_files - avg_test_files
        
        models = [c.replace("_sys_MAE", "") for c in df.columns if "_sys_MAE" in c]
        
        for m in models:
            # Extract means across folds
            s_mae = df[f'{m}_sys_MAE'].mean()
            s_me = df[f'{m}_sys_ME'].mean()
            s_sd = df[f'{m}_sys_SD'].mean()
            s_5 = df[f'{m}_sys_Within_5'].mean()
            s_10 = df[f'{m}_sys_Within_10'].mean()
            s_15 = df[f'{m}_sys_Within_15'].mean()

            d_mae = df[f'{m}_dia_MAE'].mean()
            d_me = df[f'{m}_dia_ME'].mean()
            d_sd = df[f'{m}_dia_SD'].mean()
            d_5 = df[f'{m}_dia_Within_5'].mean()
            d_10 = df[f'{m}_dia_Within_10'].mean()
            d_15 = df[f'{m}_dia_Within_15'].mean()

            rows.append({
                'Phase': phase,
                'K': k_int,
                'Model': m.upper(),
                'Train/Test Files': f"{avg_train_files:.0f}/{avg_test_files:.0f}",
                'Sys MAE': s_mae,
                'Sys ME±SD': f"{s_me:+.2f}±{s_sd:.2f}",
                'Sys <5/10/15': f"{s_5:.0f}/{s_10:.0f}/{s_15:.0f}%",
                'Dia MAE': d_mae,
                'Dia ME±SD': f"{d_me:+.2f}±{d_sd:.2f}",
                'Dia <5/10/15': f"{d_5:.0f}/{d_10:.0f}/{d_15:.0f}%"
            })

    df_res = pd.DataFrame(rows)
    df_res = df_res.sort_values(['K', 'Phase', 'Model'])
    
    # Sectioned by K-Folds
    for k in sorted(df_res['K'].unique()):
        print("\n" + "="*110)
        print(f"EXPERIMENT SET: {k}-FOLD CROSS-VALIDATION")
        print("="*110)
        
        for ph in ['deflating', 'inflating']:
            print(f"\n[ PHASE: {ph.upper()} ]")
            table = df_res[(df_res['K'] == k) & (df_res['Phase'] == ph)]
            if not table.empty:
                # Remove K from table as it's now a section header
                print(table[['Model', 'Train/Test Files', 'Sys MAE', 'Sys ME±SD', 'Sys <5/10/15', 'Dia MAE', 'Dia ME±SD', 'Dia <5/10/15']].to_string(index=False))
            else:
                print(f"  No data found.")

    print("\n" + "="*110)
    print("Full matrix generated. Use K=10 results for the primary Section 1 journal tables.")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_dir = str(FOLD_RESULTS_DIR)
    analyze_global_only(csv_dir)
