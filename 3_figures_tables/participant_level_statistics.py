"""
Participant-aware accuracy statistics for the personal-calibration results.

Each participant contributes many recordings, so recordings are not independent.
For the per-recording results of one configuration this script reports:
  * recording-weighted MAE, ME, SD (as in the article) and participant-weighted
    MAE and ME (each participant counts once: mean of the per-participant values)
  * 95% confidence intervals from a cluster bootstrap that resamples participants
    (5,000 resamples, seed 42, percentile intervals), instead of resampling recordings.
    A participant drawn more than once enters the resample once per draw (each draw has
    its own label), so participant-weighted statistics keep the resample size
  * Bland-Altman limits of agreement for repeated measurements in which the true value
    varies (Bland & Altman, J. Biopharm. Stat. 2007, 17(4):571-582, doi:10.1080/10543400701329422):
      s_d^2 = s_w^2 + s_b^2,  s_w^2 = MS_within,
      s_b^2 = max(0, (MS_between - MS_within) / ((n^2 - sum m_i^2) / ((k - 1) n)))
    compared with the naive limits mean +/- 1.96 SD that treat recordings as independent.

Outputs: results/participant_level_statistics.csv,
figures/bland_altman_repeated_measures_<model>_N<n>.png
"""
import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = 5000


def rm_loa(d, users):
    """Bland & Altman (2007) limits of agreement for repeated measures, true value varying."""
    df = pd.DataFrame({'d': d, 'u': users})
    g = df.groupby('u').d
    m_i, mean_i = g.size(), g.mean()
    n, k = len(df), len(m_i)
    grand = df.d.mean()
    ms_b = (m_i * (mean_i - grand) ** 2).sum() / (k - 1)
    ms_w = ((df.d - df.u.map(mean_i)) ** 2).sum() / (n - k)
    divisor = (n ** 2 - (m_i ** 2).sum()) / ((k - 1) * n)
    s_b2 = max(0.0, (ms_b - ms_w) / divisor)
    sd_total = np.sqrt(ms_w + s_b2)
    return grand, sd_total, np.sqrt(ms_w), np.sqrt(s_b2)


def stats(e, users):
    per_u = pd.DataFrame({'e': e, 'u': users}).groupby('u').e
    return {'MAE': np.mean(np.abs(e)), 'ME': np.mean(e), 'SD': np.std(e, ddof=1),
            'MAE_participant_weighted': per_u.apply(lambda x: np.abs(x).mean()).mean(),
            'ME_participant_weighted': per_u.mean().mean()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='cnn')
    ap.add_argument('--ncalib', type=int, default=1)
    ap.add_argument('--folds', type=int, default=10)
    args = ap.parse_args()
    rng = np.random.default_rng(42)

    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    print("=" * 100)
    print(f"PARTICIPANT-LEVEL STATISTICS: {args.model.upper()}, N = {args.ncalib}, K = {args.folds}  (mmHg)")
    print("=" * 100)
    for i, phase in enumerate(['deflating', 'inflating']):
        f = FOLD_RESULTS_DIR / f'user_training_oof_{args.model}_{phase}_N{args.ncalib}_K{args.folds}_results.csv'
        if not f.exists():
            print(f"[{phase}] {f.name} not found, skipped"); continue
        r = pd.read_csv(f)
        users = r.user_id.to_numpy()
        uniq = np.unique(users)
        idx = {u: np.where(users == u)[0] for u in uniq}
        m_i = pd.Series(users).value_counts()
        print(f"\n[{phase}] {len(r)} recordings from {len(uniq)} participants "
              f"(per participant: min {m_i.min()}, median {int(m_i.median())}, max {m_i.max()})")
        for j, k in enumerate(['sys', 'dia']):
            e = (r[f'pred_{k}'] - r[f'target_{k}']).to_numpy()
            s = stats(e, users)
            boot = []
            for _ in range(B):
                draw = rng.choice(uniq, len(uniq))
                sel = np.concatenate([idx[u] for u in draw])
                # each drawn participant gets its own label, so one drawn twice counts twice
                lab = np.concatenate([np.full(len(idx[u]), j) for j, u in enumerate(draw)])
                boot.append(stats(e[sel], lab))
            boot = pd.DataFrame(boot)
            ci = {c: np.percentile(boot[c], [2.5, 97.5]) for c in boot}
            bias, sd_rm, s_w, s_b = rm_loa(e, users)
            row = {'phase': phase, 'bp': k.upper(), 'recordings': len(r), 'participants': len(uniq), **s,
                   **{f'{c}_lo': ci[c][0] for c in ci}, **{f'{c}_hi': ci[c][1] for c in ci},
                   'naive_LoA_low': s['ME'] - 1.96 * s['SD'], 'naive_LoA_high': s['ME'] + 1.96 * s['SD'],
                   'rm_SD_total': sd_rm, 'rm_SD_within': s_w, 'rm_SD_between': s_b,
                   'rm_LoA_low': bias - 1.96 * sd_rm, 'rm_LoA_high': bias + 1.96 * sd_rm}
            rows.append(row)
            print(f"  {k.upper()}: MAE {s['MAE']:.2f} [{ci['MAE'][0]:.2f}, {ci['MAE'][1]:.2f}]"
                  f" | participant-weighted MAE {s['MAE_participant_weighted']:.2f}"
                  f" [{ci['MAE_participant_weighted'][0]:.2f}, {ci['MAE_participant_weighted'][1]:.2f}]"
                  f" | ME {s['ME']:+.2f} [{ci['ME'][0]:+.2f}, {ci['ME'][1]:+.2f}]"
                  f" | SD {s['SD']:.2f} [{ci['SD'][0]:.2f}, {ci['SD'][1]:.2f}]")
            print(f"       LoA naive {row['naive_LoA_low']:+.1f} to {row['naive_LoA_high']:+.1f}"
                  f" | repeated-measures {row['rm_LoA_low']:+.1f} to {row['rm_LoA_high']:+.1f}"
                  f" (SD within {s_w:.2f}, between {s_b:.2f})")
            ax = axes[i, j]
            mean_bp = (r[f'pred_{k}'] + r[f'target_{k}']) / 2
            ax.scatter(mean_bp, e, s=10, alpha=0.4, color='steelblue')
            ax.axhline(bias, color='black', lw=1.5, label=f'Bias {bias:+.2f}')
            for v, lab in [(row['rm_LoA_low'], 'Repeated-measures LoA'), (row['rm_LoA_high'], None)]:
                ax.axhline(v, color='firebrick', lw=1.3, ls='-', label=lab)
            for v, lab in [(row['naive_LoA_low'], 'Naive LoA (±1.96 SD)'), (row['naive_LoA_high'], None)]:
                ax.axhline(v, color='gray', lw=1.0, ls='--', label=lab)
            ax.set_title(f"{'Ramp-down' if phase == 'deflating' else 'Ramp-up'}, {'systolic' if k == 'sys' else 'diastolic'}")
            ax.set_xlabel('Mean of estimate and reference (mmHg)')
            ax.set_ylabel('Estimate − reference (mmHg)')
            ax.grid(alpha=0.3); ax.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig_path = FIGURES_DIR / f'bland_altman_repeated_measures_{args.model}_N{args.ncalib}.png'
    fig.savefig(fig_path, dpi=300)
    out = RESULTS_DIR / f'participant_level_statistics.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {out} and {fig_path}")


if __name__ == "__main__":
    main()
