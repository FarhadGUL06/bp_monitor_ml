"""
Calibration-only baseline for the personal-calibration (N = 1) results.

The baseline ignores the device signals: every evaluated recording of a participant is
"predicted" with the cuff SBP/DBP of that participant's calibration recording. If the
model only learned each participant's baseline, it would not beat this. The comparison
is made on exactly the same recordings as the model.

The calibration recording of each participant is the one used for the published
results (see results/split_manifest.csv).

Also reported for the model: within-participant tracking, i.e. the correlation between
the reference BP change and the predicted BP change relative to each participant's own
mean over the evaluated recordings (the baseline is constant within a participant, so
it has no tracking by construction).

Confidence intervals resample participants (cluster bootstrap, 5,000 resamples).
Requires results/split_manifest.csv (run split_manifest.py first).
Output: results/calibration_only_baseline.csv
"""
import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import argparse
import numpy as np
import pandas as pd

B = 5000
RNG = np.random.default_rng(42)


def cuff_labels(phase):
    lab = {}
    for f in (MEASUREMENTS_DIR / f'reference_labels_{phase}').glob('*_ref.csv'):
        r = pd.read_csv(f).iloc[0]
        lab[f.name.replace('_ref.csv', '_sig.csv')] = (r.cuff_bp_sys, r.cuff_bp_dia)
    return lab


def cluster_ci(df, stat):
    users = df.user_id.unique()
    groups = {u: g for u, g in df.groupby('user_id')}
    vals = [stat(pd.concat([groups[u] for u in RNG.choice(users, len(users))])) for _ in range(B)]
    return np.percentile(vals, [2.5, 97.5])


def evaluate(phase, manifest, labels, model, ncalib, folds):
    m = manifest[manifest.phase == phase].copy()
    cal = m[m.role == 'calibration']
    cal_bp = (cal.assign(sys=[labels[f][0] for f in cal.file_id], dia=[labels[f][1] for f in cal.file_id])
                 .groupby('user_id')[['sys', 'dia']].mean())
    ev = m[m.role == 'evaluated'][['user_id', 'file_id']].copy()
    ev['target_sys'] = [labels[f][0] for f in ev.file_id]
    ev['target_dia'] = [labels[f][1] for f in ev.file_id]
    ev['base_sys'] = ev.user_id.map(cal_bp['sys'])
    ev['base_dia'] = ev.user_id.map(cal_bp['dia'])

    res_file = FOLD_RESULTS_DIR / f'user_training_oof_{model}_{phase}_N{ncalib}_K{folds}_results.csv'
    has_model = res_file.exists()
    if has_model:
        pr = pd.read_csv(res_file)[['file_id', 'pred_sys', 'pred_dia']]
        ev = ev.merge(pr, on='file_id', how='inner')

    rows = []
    for k in ['sys', 'dia']:
        e_base = ev[f'base_{k}'] - ev[f'target_{k}']
        row = {'phase': phase, 'bp': k.upper(), 'recordings': len(ev),
               'participants': ev.user_id.nunique(),
               'baseline_MAE': e_base.abs().mean(), 'baseline_ME': e_base.mean(), 'baseline_SD': e_base.std()}
        lo, hi = cluster_ci(ev.assign(e=e_base.abs()), lambda d: d.e.mean())
        row.update(baseline_MAE_lo=lo, baseline_MAE_hi=hi)
        if has_model:
            e_mod = ev[f'pred_{k}'] - ev[f'target_{k}']
            row.update(model_MAE=e_mod.abs().mean(), model_ME=e_mod.mean(), model_SD=e_mod.std())
            lo, hi = cluster_ci(ev.assign(e=e_mod.abs()), lambda d: d.e.mean())
            row.update(model_MAE_lo=lo, model_MAE_hi=hi)
            diff = ev.assign(d=e_mod.abs() - e_base.abs())
            lo, hi = cluster_ci(diff, lambda d: d.d.mean())
            row.update(MAE_difference=diff.d.mean(), MAE_difference_lo=lo, MAE_difference_hi=hi,
                       model_better_pct=float((e_mod.abs() < e_base.abs()).mean() * 100))
            dev_t = ev[f'target_{k}'] - ev.groupby('user_id')[f'target_{k}'].transform('mean')
            dev_p = ev[f'pred_{k}'] - ev.groupby('user_id')[f'pred_{k}'].transform('mean')
            row['model_within_participant_r'] = float(np.corrcoef(dev_t, dev_p)[0, 1])
        rows.append(row)
    return rows, has_model, res_file.name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='cnn')
    ap.add_argument('--ncalib', type=int, default=1)
    ap.add_argument('--folds', type=int, default=10)
    args = ap.parse_args()

    man_path = RESULTS_DIR / 'split_manifest.csv'
    if not man_path.exists():
        raise SystemExit(f"{man_path} not found: run 3_figures_tables/split_manifest.py first")
    manifest = pd.read_csv(man_path)

    rows = []
    print("=" * 96)
    print(f"CALIBRATION-ONLY BASELINE vs {args.model.upper()} (N = {args.ncalib}, K = {args.folds}); "
          "MAE in mmHg, [95% CI resampling participants]")
    print("=" * 96)
    for phase in ['deflating', 'inflating']:
        labels = cuff_labels(phase)
        r, has_model, fname = evaluate(phase, manifest, labels, args.model, args.ncalib, args.folds)
        rows += r
        print(f"\n[{phase}] {r[0]['recordings']} recordings, {r[0]['participants']} participants"
              + ("" if has_model else f"   (model results {fname} not found: baseline only)"))
        for x in r:
            line = (f"  {x['bp']}: baseline MAE {x['baseline_MAE']:.2f} [{x['baseline_MAE_lo']:.2f}, {x['baseline_MAE_hi']:.2f}]"
                    f", ME {x['baseline_ME']:+.2f} ± {x['baseline_SD']:.2f}")
            if has_model:
                line += (f"  |  model MAE {x['model_MAE']:.2f} [{x['model_MAE_lo']:.2f}, {x['model_MAE_hi']:.2f}]"
                         f", ME {x['model_ME']:+.2f} ± {x['model_SD']:.2f}"
                         f"  |  model - baseline {x['MAE_difference']:+.2f} [{x['MAE_difference_lo']:+.2f}, {x['MAE_difference_hi']:+.2f}]"
                         f", model better on {x['model_better_pct']:.0f}% of recordings"
                         f", within-participant r = {x['model_within_participant_r']:.2f}")
            print(line)
    out = RESULTS_DIR / 'calibration_only_baseline.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
