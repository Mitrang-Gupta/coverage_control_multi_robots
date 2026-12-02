"""
Turn a Robotarium log.txt into numbers, plots and the .npy files the analysis expects.

The Robotarium returns a log file but no data files, so robotarium_submit.py prints every
measurement to stdout as "CSV," lines. This script recovers them.

    python3 parse_hardware_log.py log.txt
    python3 parse_hardware_log.py log.txt --out hardware_run --label "Robotarium hardware"

Writes into the output directory:
    coverage_positions.npy, coverage_time.npy, coverage_H.npy,
    coverage_min_separation.npy, coverage_estimator_rmse.npy   (same format as a local run)
    hardware_data.csv        the raw recovered rows
    hardware_summary.png     cost, separation and estimator error over time
    summary.json             the headline numbers

Then, for the comparison against the uniform and oracle baselines:
    python3 analyze_validation.py --robotarium <output directory>

Needs numpy and matplotlib only.
"""
import argparse, json, os, sys
import numpy as np


def parse(path):
    """Each line is: CSV,iter,t,H,minsep,rmse,x0,y0,x1,y1,...  (rmse = -1 when not sampled)"""
    rows, bad = [], 0
    with open(path, errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line.startswith('CSV,'):
                continue
            parts = line[4:].split(',')
            try:
                v = [float(x) for x in parts]
            except ValueError:
                bad += 1
                continue
            if len(v) < 7 or (len(v) - 5) % 2:
                bad += 1
                continue
            rows.append(v)
    if bad:
        print(f'  skipped {bad} malformed CSV line(s) (a truncated log is normal '
              f'if the run was cut short)')
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log', help='log.txt downloaded from the Robotarium experiment page')
    ap.add_argument('--out', default='hardware_run')
    ap.add_argument('--label', default='Robotarium hardware')
    a = ap.parse_args()

    rows = parse(a.log)
    if not rows:
        sys.exit('No "CSV," lines found. Either the run was killed before the first log line, '
                 'or it was not the instrumented version of robotarium_submit.py.')
    os.makedirs(a.out, exist_ok=True)

    n = len(rows)
    N = (len(rows[0]) - 5) // 2
    it = np.array([r[0] for r in rows])
    t = np.array([r[1] for r in rows])
    H = np.array([r[2] for r in rows])
    sep = np.array([r[3] for r in rows])
    rmse = np.array([r[4] for r in rows])
    rmse[rmse < 0] = np.nan
    P = np.array([r[5:] for r in rows]).reshape(n, N, 2)

    print(f'recovered {n} samples, {N} robots, {t[0]:.1f}--{t[-1]:.1f} s '
          f'(every {np.median(np.diff(it)):.0f} iterations)')

    np.save(os.path.join(a.out, 'coverage_positions.npy'), P)
    np.save(os.path.join(a.out, 'coverage_time.npy'), t)
    np.save(os.path.join(a.out, 'coverage_H.npy'), H)
    np.save(os.path.join(a.out, 'coverage_min_separation.npy'), sep)
    np.save(os.path.join(a.out, 'coverage_estimator_rmse.npy'), rmse)
    with open(os.path.join(a.out, 'hardware_data.csv'), 'w') as f:
        f.write('iteration,time_s,H,min_separation_m,estimator_rmse,'
                + ','.join(f'x{i},y{i}' for i in range(N)) + '\n')
        for r in rows:
            f.write(','.join(f'{x:.6g}' for x in r) + '\n')

    half = n // 2
    s = dict(label=a.label, samples=n, robots=N, duration_s=float(t[-1]),
             H_second_half=float(np.nanmean(H[half:])), H_whole=float(np.nanmean(H)),
             min_separation_m=float(np.min(sep)), mean_separation_m=float(np.mean(sep)),
             estimator_rmse_second_half=float(np.nanmean(rmse[half:])))
    json.dump(s, open(os.path.join(a.out, 'summary.json'), 'w'), indent=2)

    print(f'\n{a.label}')
    print(f"  duration                      {s['duration_s']:8.1f} s")
    print(f"  mean coverage cost H (2nd half){s['H_second_half']:7.4f}   <- the headline number")
    print(f"  mean coverage cost H (whole)  {s['H_whole']:8.4f}")
    print(f"  minimum separation            {s['min_separation_m']:8.3f} m  "
          f"(safety limit 0.15, robot diameter 0.11)")
    print(f"  mean separation               {s['mean_separation_m']:8.3f} m")
    print(f"  estimator RMSE (2nd half)     {s['estimator_rmse_second_half']:8.3f}")
    if s['min_separation_m'] < 0.15:
        print('  WARNING: separation dropped below the 0.15 m safety distance.')
    print('\nHow to read these:')
    print('  H is the coverage cost against the true plume; LOWER is better. For reference the')
    print('  Robotarium simulator gave 0.0815 learned, 0.0937 not learning, 0.0735 oracle.')
    print('  Minimum separation must stay above 0.15 m for the safety claim to hold.')
    print('  Estimator RMSE is how wrong the learned map is; around 0.2 is expected and fine,')
    print('  because the robots only ever sample a small part of the arena.')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(19, 4))
    ax[0].plot(t, H, color='tab:blue')
    ax[0].axhline(0.0937, ls='--', c='tab:red', label='no learning (sim)')
    ax[0].axhline(0.0735, ls='--', c='tab:green', label='oracle (sim)')
    ax[0].set_xlabel('time (s)'); ax[0].set_ylabel('coverage cost H')
    ax[0].set_title('Coverage cost (lower is better)'); ax[0].legend(fontsize=8)
    ax[1].plot(t, sep, color='tab:blue')
    ax[1].axhline(0.15, ls='--', c='k', label='safety distance 0.15 m')
    ax[1].axhline(0.11, ls=':', c='gray', label='robot diameter 0.11 m')
    ax[1].set_xlabel('time (s)'); ax[1].set_ylabel('min separation (m)')
    ax[1].set_ylim(0, max(0.2, float(np.max(sep)) * 1.1))
    ax[1].set_title('Safety'); ax[1].legend(fontsize=8)
    ok = ~np.isnan(rmse)
    ax[2].plot(t[ok], rmse[ok], color='tab:blue')
    ax[2].set_xlabel('time (s)'); ax[2].set_ylabel('density RMSE')
    ax[2].set_title('Estimator error')
    for i in range(N):
        ax[3].plot(P[:, i, 0], P[:, i, 1], lw=1)
        ax[3].plot(P[-1, i, 0], P[-1, i, 1], 'o', ms=5)
    ax[3].add_patch(plt.Rectangle((-1.6, -1.0), 3.2, 2.0, fill=False, ec='k'))
    ax[3].set_xlim(-1.75, 1.75); ax[3].set_ylim(-1.15, 1.15); ax[3].set_aspect('equal')
    ax[3].set_xlabel('x (m)'); ax[3].set_ylabel('y (m)'); ax[3].set_title('Robot trajectories')
    fig.suptitle(a.label)
    fig.tight_layout()
    png = os.path.join(a.out, 'hardware_summary.png')
    fig.savefig(png, dpi=140)
    print(f'\nwrote {png}')
    print(f'wrote {a.out}/hardware_data.csv, summary.json and the .npy files')
    print(f'\nNext, for the comparison against both baselines:')
    print(f'    python3 analyze_validation.py --robotarium {a.out}')


if __name__ == '__main__':
    main()
