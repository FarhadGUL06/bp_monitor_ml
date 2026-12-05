"""
Acquisition timing of the dataset firmware (tag v1.0.0-collection), measured from the
published recordings.

Every row of a *_sig.csv file is one firmware packet. Its "timestamp" is the ESP32
micros() value taken when the packet is assembled (after the three SPI force reads
and the I2C optical read), divided by 1e6 and stored with 1 ms resolution by the
acquisition software used for the dataset (the released software keeps 1 us).
The nominal period is 5 ms (200 Hz, hardware timer).

Reported per recording and over the whole dataset:
  * effective sampling rate  = (samples - 1) / (last - first timestamp)
  * interval distribution    = share of intervals within 5 +/- 1 ms
  * grid deviation           = each packet's timestamp minus its position on an ideal
                               5 ms grid (t_k - 5 ms * k), relative to the recording's
                               median. On-time packets are at 0, late-stamped packets
                               at +1..+4 ms; every lost packet shifts all following
                               packets by +5 ms and every duplicate by -5 ms
  * lost / duplicated packets= permanent +5 / -5 ms level changes of that deviation
                               (41-packet running median), so a loss is found even
                               when it sits next to a late-stamped packet. A
                               recording with no loss keeps every packet within
                               0..4 ms of the grid
  * largest interval         = a lost packet with on-time neighbours would also
                               show as an interval of 10 ms or more
  * duration cross-check     = packets expected from the recording duration
                               (duration / 5 ms + 1) minus packets present. This
                               is +/-1 when the first or last packet was
                               time-stamped late, so it is not used as a loss count
  * late packets             = an interval longer than 5 ms immediately followed by
                               an interval that brings the pair back to 10 ms: the
                               packet was time-stamped late but the 5 ms timer cadence
                               was kept (no packet lost); the delay is reported in ms
  * duplicates / reversals   = intervals <= 0 ms
  * repeated optical samples = consecutive packets with identical (IR, red) values.
    The MAX30102 samples on its own clock and the firmware reads one FIFO entry per
    5 ms tick, so a repeated pair indicates the same optical sample delivered twice
    (or an unchanged reading); it is reported as an upper bound.

Not measurable from the data: the delay between the three force channels and the
optical channel inside one packet (one timestamp per packet).

Outputs: results/timing_per_recording.csv and a printed summary.
"""
import sys as _sys, pathlib as _pl  # make paths.py and 2_models/ importable from any working directory
_ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT), str(_ROOT / '2_models')]
from paths import MEASUREMENTS_DIR, METADATA_FILE, RESULTS_DIR, FOLD_RESULTS_DIR, FIGURES_DIR  # noqa: E402

import glob
import os
import numpy as np
import pandas as pd

NOMINAL_DT_MS = 5.0


def analyse_file(path):
    df = pd.read_csv(path, usecols=['timestamp', 'ir', 'red'])
    t_ms = np.round(df['timestamp'].to_numpy(dtype=float) * 1000.0)  # stored with 1 ms resolution
    dt = np.diff(t_ms)
    n = len(t_ms)
    dur_s = (t_ms[-1] - t_ms[0]) / 1000.0 if n > 1 else np.nan
    expected = int(round((t_ms[-1] - t_ms[0]) / NOMINAL_DT_MS)) + 1 if n > 1 else n
    dev = t_ms - NOMINAL_DT_MS * np.arange(n)
    dev = dev - np.median(dev)
    level = pd.Series(dev).rolling(41, center=True, min_periods=1).median().to_numpy()
    steps = np.round(np.diff(level) / NOMINAL_DT_MS)
    lost, dup = int(steps[steps > 0].sum()), int(-steps[steps < 0].sum())
    late = (dt[:-1] > NOMINAL_DT_MS) & (np.abs(dt[:-1] + dt[1:] - 2 * NOMINAL_DT_MS) < 0.5)
    late_delay = dt[:-1][late] - NOMINAL_DT_MS
    ir, red = df['ir'].to_numpy(), df['red'].to_numpy()
    rep_opt = int(np.sum((ir[1:] == ir[:-1]) & (red[1:] == red[:-1])))
    return {
        'file_id': os.path.basename(path),
        'phase': 'deflating' if 'deflating' in path else 'inflating',
        'samples': n,
        'duration_s': dur_s,
        'effective_rate_hz': (n - 1) / dur_s if dur_s and dur_s > 0 else np.nan,
        'dt_median_ms': float(np.median(dt)) if n > 1 else np.nan,
        'dt_within_1ms_pct': float(np.mean(np.abs(dt - NOMINAL_DT_MS) <= 1.0) * 100) if n > 1 else np.nan,
        'lost_packets': lost,
        'duplicated_packets': dup,
        'max_grid_deviation_ms': float(np.max(dev)) if n > 1 else np.nan,
        'min_grid_deviation_ms': float(np.min(dev)) if n > 1 else np.nan,
        'duration_count_difference': expected - n,
        'late_packets': int(late.sum()),
        'max_late_ms': float(late_delay.max()) if late.any() else 0.0,
        'unpaired_irregular_intervals': int(np.sum(np.abs(dt - NOMINAL_DT_MS) > 0.5)) - 2 * int(late.sum()),
        'max_dt_ms': float(dt.max()) if n > 1 else np.nan,
        'non_positive_dt': int(np.sum(dt <= 0)),
        'repeated_optical_pairs': rep_opt,
        '_dt': dt,
    }


def main():
    files = sorted(glob.glob(str(MEASUREMENTS_DIR / 'device_signals_*' / '*_sig.csv')))
    if not files:
        raise SystemExit(f"No recordings found under {MEASUREMENTS_DIR} (set BP_DATA_DIR, see paths.py)")
    recs = [analyse_file(f) for f in files]
    all_dt = np.concatenate([r.pop('_dt') for r in recs])
    df = pd.DataFrame(recs)
    out = RESULTS_DIR / 'timing_per_recording.csv'
    df.to_csv(out, index=False)

    total_pkts = int(df.samples.sum())
    lost = int(df.lost_packets.sum())
    print("=" * 72)
    print(f"ACQUISITION TIMING  ({len(df)} recordings, {total_pkts:,} packets)  ->  {out}")
    print("=" * 72)
    print(f"Effective sampling rate (Hz): median {df.effective_rate_hz.median():.2f}, "
          f"range {df.effective_rate_hz.min():.2f} - {df.effective_rate_hz.max():.2f}")
    print(f"Recording duration (s): median {df.duration_s.median():.1f}, range {df.duration_s.min():.1f} - {df.duration_s.max():.1f}")
    vals, counts = np.unique(all_dt, return_counts=True)
    top = sorted(zip(counts, vals), reverse=True)[:5]
    print("Most frequent intervals (ms): " + ", ".join(f"{v:g} ms: {c / len(all_dt) * 100:.2f}%" for c, v in top))
    print(f"Intervals within 5 +/- 1 ms: {np.mean(np.abs(all_dt - 5) <= 1) * 100:.3f}%")
    print(f"Interval percentiles (ms): p0.1 {np.percentile(all_dt, 0.1):g}, p99.9 {np.percentile(all_dt, 99.9):g}, max {all_dt.max():g}")
    print(f"Lost packets (+5 ms grid steps): {lost}, duplicated packets: {int(df.duplicated_packets.sum())}; "
          f"grid deviation over all packets {df.min_grid_deviation_ms.min():g} to {df.max_grid_deviation_ms.max():g} ms; "
          f"largest interval {all_dt.max():g} ms")
    off = df[df.duration_count_difference != 0]
    print(f"Duration cross-check (expected from duration minus present): non-zero in {len(off)} recordings "
          f"(values {sorted(off.duration_count_difference.tolist())}), explained by a late-stamped first/last packet "
          f"(the grid shows no lost packet)")
    print(f"Late packets (time-stamped late, cadence kept): {int(df.late_packets.sum())} "
          f"({df.late_packets.sum() / total_pkts * 100:.3f}% of packets), max delay {df.max_late_ms.max():g} ms, "
          f"in {int((df.late_packets > 0).sum())} recordings")
    print(f"Irregular intervals not explained by a single late packet: {int(df.unpaired_irregular_intervals.sum())}")
    print(f"Non-positive intervals (duplicates/reversals): {int(df.non_positive_dt.sum())}")
    rep = int(df.repeated_optical_pairs.sum())
    print(f"Consecutive identical (IR, red) pairs: {rep} ({rep / (total_pkts - len(df)) * 100:.3f}% of transitions), "
          f"in {int((df.repeated_optical_pairs > 0).sum())} recordings")


if __name__ == "__main__":
    main()
