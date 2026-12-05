"""
Zero-load baseline stability of the three force sensors over the data-collection period.

Source: every reference label (*_ref.csv) stores the zero-load codes p1_zero, p2_zero,
p3_zero measured by the acquisition software's 10 s startup taring, and the date/time.
Recordings made within one software session share the same values, so each distinct
(participant, p1_zero, p2_zero, p3_zero) combination is one taring session.

Reported:
  * observation schedule: number of taring sessions, distinct days, first/last date
  * per channel: change between the first and last day (daily means), least-squares
    trend over the whole period, peak-to-peak range of the daily means (max - min)
  * the same quantities expressed as an equivalent force error (g and N), using the
    calibrated stage-1 channel weights (W_LIN, g per code; the stage-2 correction is ~1:1)
  * the percentage reported in the companion article and its denominator: change of the
    summed zero-load codes of the three channels between the first and the last
    participant, divided by the first participant's summed codes

Only the zero offset at each software start is observed. Startup taring removes this
offset for every session; gain drift, creep, hysteresis and within-session drift are
not observable from these data.

Outputs: results/baseline_drift_sessions.csv, results/baseline_drift_summary.csv,
figures/baseline_drift.png
"""
import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from signal_processing import Coeffs

W = {'p1': Coeffs.W1_LIN, 'p2': Coeffs.W2_LIN, 'p3': Coeffs.W3_LIN}  # g per code
G_TO_N = 0.00980665


def load_sessions():
    rows = []
    for f in glob.glob(str(MEASUREMENTS_DIR / 'reference_labels_*' / '*_ref.csv')):
        r = pd.read_csv(f).iloc[0]
        rows.append({'user_id': r.user_id, 'time': pd.to_datetime(r.timestamp),
                     'p1': r.p1_zero, 'p2': r.p2_zero, 'p3': r.p3_zero})
    df = pd.DataFrame(rows)
    sessions = (df.groupby(['user_id', 'p1', 'p2', 'p3'], as_index=False)
                  .agg(time=('time', 'min'), recordings=('time', 'size'))
                  .sort_values('time').reset_index(drop=True))
    sessions['day'] = sessions.time.dt.normalize()
    return sessions, df


def main():
    s, recordings = load_sessions()
    s.to_csv(RESULTS_DIR / 'baseline_drift_sessions.csv', index=False)
    daily = s.groupby('day')[['p1', 'p2', 'p3']].mean()
    days = (daily.index - daily.index[0]).days.to_numpy()

    rows = []
    for ch in ['p1', 'p2', 'p3']:
        y = daily[ch].to_numpy()
        slope = np.polyfit(days, y, 1)[0]
        rows.append({'channel': ch.upper(),
                     'first_day_codes': y[0], 'last_day_codes': y[-1],
                     'change_codes': y[-1] - y[0],
                     'trend_codes_over_period': slope * days[-1],
                     'peak_to_peak_codes': y.max() - y.min(),
                     'session_sd_codes': s[ch].std()})
    t = pd.DataFrame(rows)
    for col in ['change', 'trend', 'peak_to_peak']:
        src = {'change': 'change_codes', 'trend': 'trend_codes_over_period', 'peak_to_peak': 'peak_to_peak_codes'}[col]
        t[f'{col}_g'] = [t.loc[i, src] * W[c.lower()] for i, c in enumerate(t.channel)]

    # Combined mass-equivalent offset (what an untared measurement would show)
    mass_eq = sum(daily[c] * W[c] for c in W)
    mass_rel = mass_eq - mass_eq.iloc[0]
    # Companion-article definition: per participant, mean over that participant's recordings
    per_user = (recordings.assign(total=recordings.p1 + recordings.p2 + recordings.p3).groupby('user_id')
                  .agg(time=('time', 'min'), total=('total', 'mean')).sort_values('time'))
    first_total, last_total = per_user.total.iloc[0], per_user.total.iloc[-1]
    summary = pd.DataFrame([{
        'taring_sessions': len(s), 'participants': s.user_id.nunique(),
        'days_with_sessions': len(daily), 'first_day': daily.index[0].date(), 'last_day': daily.index[-1].date(),
        'period_days': int(days[-1]),
        'combined_change_g': mass_rel.iloc[-1],
        'combined_peak_to_peak_g': mass_rel.max() - mass_rel.min(),
        'combined_change_N': mass_rel.iloc[-1] * G_TO_N,
        'combined_peak_to_peak_N': (mass_rel.max() - mass_rel.min()) * G_TO_N,
        'article_pct_change': (last_total - first_total) / first_total * 100,
        'article_pct_numerator_codes': last_total - first_total,
        'article_pct_denominator_codes': first_total,
    }])
    t.to_csv(RESULTS_DIR / 'baseline_drift_summary.csv', index=False)
    summary.to_csv(RESULTS_DIR / 'baseline_drift_summary.csv', mode='a', index=False)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ch, col in zip(['p1', 'p2', 'p3'], ['royalblue', 'forestgreen', '#CC5500']):
        axes[0].plot(s.time, s[ch] - daily[ch].iloc[0], 'o', ms=3, alpha=0.5, color=col, label=f'{ch.upper()} (sessions)')
        axes[0].plot(daily.index, daily[ch] - daily[ch].iloc[0], '-', color=col, lw=1.2)
    axes[0].set_ylabel('Zero-load code change\nfrom first day (codes)')
    axes[0].legend(ncol=3, fontsize=9)
    axes[1].plot(daily.index, mass_rel, 'o-', color='black', ms=4)
    axes[1].set_ylabel('Mass-equivalent offset\nchange (g)')
    axes[1].set_xlabel('Date')
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle('Zero-load baseline at each software start (removed by startup taring)', fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / 'baseline_drift.png', dpi=300)

    pd.set_option('display.width', 200)
    print("=" * 72)
    print("ZERO-LOAD BASELINE DRIFT")
    print("=" * 72)
    sm = summary.iloc[0]
    print(f"{sm.taring_sessions} taring sessions from {sm.participants} participants on {sm.days_with_sessions} days, "
          f"{sm.first_day} to {sm.last_day} ({sm.period_days} days)")
    print(t[['channel', 'first_day_codes', 'last_day_codes', 'change_codes', 'change_g', 'trend_codes_over_period',
             'trend_g', 'peak_to_peak_codes', 'peak_to_peak_g']].round(2).to_string(index=False))
    print(f"Combined equivalent force change first->last day: {sm.combined_change_g:+.2f} g ({sm.combined_change_N:+.3f} N); "
          f"peak-to-peak range of daily means {sm.combined_peak_to_peak_g:.2f} g ({sm.combined_peak_to_peak_N:.3f} N)")
    print(f"Companion-article percentage: {sm.article_pct_change:+.2f}% = {sm.article_pct_numerator_codes:+.1f} codes "
          f"/ {sm.article_pct_denominator_codes:.1f} codes (summed zero-load codes, first vs last participant)")


if __name__ == "__main__":
    main()
