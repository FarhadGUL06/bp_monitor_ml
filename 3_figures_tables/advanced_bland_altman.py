"""
Bland-Altman plots of the personalized 1D-CNN (N = 1, K = 10) against the reference cuff,
one figure per protocol (figures/advanced_bland_altman_<phase>.png).

Each participant contributes several recordings, so recordings are not independent.
The plot therefore shows:
  * mean bias (solid line)
  * 95% limits of agreement for repeated measurements in which the true value varies
    (Bland & Altman, J Biopharm Stat 2007;17(4):571-582, section 5; dashed lines).
    The naive limits (mean +/- 1.96 SD, recordings treated as independent) are saved
    in the summary table for comparison; they differ by less than 0.1 mmHg here
  * shaded bands: 95% confidence intervals of the bias and of both repeated-measures
    limits from a cluster bootstrap that resamples participants (5,000 resamples,
    seed 42, percentile intervals)
No regression of the error on the mean is drawn: tested with participant resampling, the
slopes are not distinguishable from zero for the ramp-down protocol, and because the
estimate is anchored to each participant's calibration value the error is expected to
correlate with the reference by construction.
The numbers are printed and saved to results/bland_altman_summary.csv.
"""
import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

B = 5000
SEED = 42


def rm_loa(d, users):
    """Bias and repeated-measures SD (Bland & Altman 2007, true value varying)."""
    df = pd.DataFrame({'d': d, 'u': users})
    g = df.groupby('u').d
    m_i, mean_i = g.size(), g.mean()
    n, k = len(df), len(m_i)
    grand = df.d.mean()
    ms_b = (m_i * (mean_i - grand) ** 2).sum() / (k - 1)
    ms_w = ((df.d - df.u.map(mean_i)) ** 2).sum() / (n - k)
    divisor = (n ** 2 - (m_i ** 2).sum()) / ((k - 1) * n)
    s_b2 = max(0.0, (ms_b - ms_w) / divisor)
    return grand, float(np.sqrt(ms_w + s_b2))


def cluster_bootstrap(d, means, users, rng):
    """Participant-resampled bias, repeated-measures limits and error-on-mean slope.
    Each drawn participant gets its own label, so a participant drawn twice counts twice."""
    uniq = np.unique(users)
    idx = {u: np.where(users == u)[0] for u in uniq}
    out = []
    for _ in range(B):
        draw = rng.choice(uniq, len(uniq))
        sel = np.concatenate([idx[u] for u in draw])
        lab = np.concatenate([np.full(len(idx[u]), j) for j, u in enumerate(draw)])
        bias, sd = rm_loa(d[sel], lab)
        out.append((bias, bias - 1.96 * sd, bias + 1.96 * sd, stats.linregress(means[sel], d[sel]).slope))
    return np.percentile(np.array(out), [2.5, 97.5], axis=0)


def plot_one(df, key, ax, title, color, rng):
    target, pred = df[f'target_{key}'].to_numpy(), df[f'pred_{key}'].to_numpy()
    users = df['user_id'].to_numpy()
    means, d = (target + pred) / 2.0, pred - target
    bias, sd_rm = rm_loa(d, users)
    lo, hi = bias - 1.96 * sd_rm, bias + 1.96 * sd_rm
    sd = d.std(ddof=1)
    ci = cluster_bootstrap(d, means, users, rng)

    ax.scatter(means, d, alpha=0.4, color=color, s=25)
    ax.axhspan(ci[0, 0], ci[1, 0], color='black', alpha=0.15)
    ax.axhline(bias, color='black', lw=2, label=f'Bias {bias:+.2f} [{ci[0, 0]:+.2f}, {ci[1, 0]:+.2f}]')
    ax.axhspan(ci[0, 1], ci[1, 1], color='red', alpha=0.1)
    ax.axhspan(ci[0, 2], ci[1, 2], color='red', alpha=0.1)
    ax.axhline(hi, color='red', ls='--', lw=1.5, label=f'Limits of agreement {lo:+.1f} / {hi:+.1f}')
    ax.axhline(lo, color='red', ls='--', lw=1.5)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Mean of reference and estimate (mmHg)', fontsize=11)
    ax.set_ylabel('Estimate - reference (mmHg)', fontsize=11)
    ax.set_ylim([-30, 30])
    ax.set_xlim([40, 180])
    ax.legend(loc='upper right', fontsize=8, frameon=True)
    return {'bias': bias, 'bias_lo': ci[0, 0], 'bias_hi': ci[1, 0],
            'loa_low': lo, 'loa_low_lo': ci[0, 1], 'loa_low_hi': ci[1, 1],
            'loa_high': hi, 'loa_high_lo': ci[0, 2], 'loa_high_hi': ci[1, 2],
            'naive_loa_low': bias - 1.96 * sd, 'naive_loa_high': bias + 1.96 * sd,
            'slope_error_on_mean': stats.linregress(means, d).slope,
            'slope_lo': ci[0, 3], 'slope_hi': ci[1, 3]}


def run_advanced_analysis():
    rng = np.random.default_rng(SEED)
    rows = []
    for phase, label in [('deflating', 'Ramp-down'), ('inflating', 'Ramp-up')]:
        df = pd.read_csv(FOLD_RESULTS_DIR / f'user_training_oof_cnn_{phase}_N1_K10_results.csv')
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.suptitle(f'Bland-Altman: {label} (personalized 1D-CNN, N = 1; '
                     f'{len(df)} recordings, {df.user_id.nunique()} participants)', fontsize=16, fontweight='bold')
        for i, (key, name) in enumerate([('sys', 'Systolic'), ('dia', 'Diastolic')]):
            r = plot_one(df, key, axes[i], name, '#2c3e50' if key == 'sys' else '#2980b9', rng)
            rows.append({'phase': phase, 'bp': key.upper(), 'recordings': len(df),
                         'participants': df.user_id.nunique(), **r})
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        path = FIGURES_DIR / f'advanced_bland_altman_{phase}.png'
        plt.savefig(path, dpi=300)
        plt.close(fig)
        print(f"Saved {path}")
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / 'bland_altman_summary.csv', index=False)
    pd.set_option('display.width', 200)
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)
    run_advanced_analysis()
