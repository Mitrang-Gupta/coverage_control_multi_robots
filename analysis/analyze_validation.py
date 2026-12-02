"""
Validation figures from a LOGGED run (Gazebo or Robotarium). Imports the algorithm from ../coverage, so there is one source of truth.

  python3 analyze_validation.py --gazebo coverage_gazebo.npz
  python3 analyze_validation.py --robotarium DIR     # DIR holds coverage_positions.npy and coverage_time.npy
  options: --seed 7 (plume seed used by the run), --out results_validation

From the logged robot positions and the TRUE plume it recomputes:
  1. centroid error      mean_i |p_i - C_i(t)|, C_i = centroid of Voronoi cell i under the true phi(t)
  2. covering radius     max_q min_i |q - p_i| (whole arena), and the same restricted to where phi >= 0.5 max phi
  3. coverage cost H     with the true phi(t)
and compares them with two baselines simulated in plain NumPy from the SAME start positions and time steps:
  oracle   = Lloyd coverage with the true phi(t) known at every step
  uniform  = static uniform coverage (density = 1, never learns)
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'coverage'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import Domain, voronoi_centroids, coverage_control, pairwise_cbf, min_separation
from field import PlumeField


def load(args):
    if args.gazebo:
        d = np.load(args.gazebo)
        return d['t'], d['P']
    t = np.load(os.path.join(args.robotarium, 'coverage_time.npy'))
    P = np.load(os.path.join(args.robotarium, 'coverage_positions.npy'))
    return t, P


def metrics(P, t, dom, plume, stride=1):
    idx = np.arange(0, len(t), stride)
    ce, cem, cr, crw, H = [], [], [], [], []
    for k in idx:
        phi = plume.value(dom.Q, t[k])
        C, _, lab, h = voronoi_centroids(P[k], dom.Q, phi, dom.dA)
        e = np.linalg.norm(P[k] - C, axis=1)
        dist = np.linalg.norm(dom.Q[:, None, :] - P[k][None, :, :], axis=2).min(axis=1)
        ce.append(e.mean()); cem.append(e.max())
        cr.append(dist.max()); crw.append(dist[phi >= 0.5 * phi.max()].max()); H.append(h)
    return dict(t=t[idx], centroid_err=np.array(ce), centroid_err_max=np.array(cem),
                cover_radius=np.array(cr), cover_radius_dense=np.array(crw), H=np.array(H))


def simulate_baseline(P0, t, dom, plume, mode, vmax=0.15):
    """Kinematic Lloyd run in NumPy with the same time steps as the log."""
    P = P0.copy(); out = [P.copy()]
    for k in range(len(t) - 1):
        dt = t[k + 1] - t[k]
        w = plume.value(dom.Q, t[k]) if mode == 'oracle' else np.ones(len(dom.Q))
        C, _, _, _ = voronoi_centroids(P, dom.Q, w, dom.dA)
        U = coverage_control(P, C, gain=1.0, vmax=vmax)
        U = pairwise_cbf(P, U, d_safe=0.15, gamma=5.0, vmax=0.2)
        P = dom.clip(P + U * dt, 0.06)
        out.append(P.copy())
    return np.array(out)


def half_mean(x):
    return float(np.mean(x[len(x) // 2:]))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--gazebo'); g.add_argument('--robotarium')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--stride', type=int, default=3, help='evaluate every n-th logged step')
    ap.add_argument('--out', default='results_validation')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    t, P = load(a)
    t = t - t[0]
    dom = Domain(-1.6, 1.6, -1.0, 1.0, res=0.04)
    plume = PlumeField(drift=True, seed=a.seed)
    print(f'{len(t)} steps, {P.shape[1]} robots, duration {t[-1]:.1f} s')

    runs = {'learned (this run)': P}
    for mode, name in [('oracle', 'oracle (knows phi)'), ('uniform', 'static uniform')]:
        print('simulating baseline:', name)
        runs[name] = simulate_baseline(P[0], t, dom, plume, mode)

    M = {name: metrics(X, t, dom, plume, a.stride) for name, X in runs.items()}
    sep = {name: np.array([min_separation(x) for x in X]) for name, X in runs.items()}

    cols = {'learned (this run)': '#1f77b4', 'oracle (knows phi)': '#2ca02c', 'static uniform': '#d62728'}
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for name, m in M.items():
        ax[0, 0].plot(m['t'], m['H'], color=cols[name], label=name)
        ax[0, 1].plot(m['t'], m['centroid_err'], color=cols[name], label=name)
        ax[1, 0].plot(m['t'], m['cover_radius'], color=cols[name], label=name)
        ax[1, 1].plot(m['t'], m['cover_radius_dense'], color=cols[name], label=name)
    for axx, ttl, yl in [(ax[0, 0], 'Coverage cost H (true phi)', 'H'),
                         (ax[0, 1], 'Mean centroid error', 'm'),
                         (ax[1, 0], 'Covering radius (whole arena)', 'm'),
                         (ax[1, 1], 'Covering radius (where phi >= 0.5 max)', 'm')]:
        axx.set_title(ttl); axx.set_ylabel(yl); axx.set_xlabel('time (s)'); axx.grid(alpha=0.3)
    ax[0, 0].legend()
    fig.tight_layout(); fig.savefig(os.path.join(a.out, 'validation_figures.png'), dpi=150)

    fig2, ax2 = plt.subplots(figsize=(7, 3.5))
    for name, s in sep.items():
        ax2.plot(t, s, color=cols[name], label=name)
    ax2.axhline(0.15, color='k', ls='--', lw=1, label='d_safe = 0.15 m')
    ax2.set_xlabel('time (s)'); ax2.set_ylabel('min separation (m)'); ax2.legend(); ax2.grid(alpha=0.3)
    fig2.tight_layout(); fig2.savefig(os.path.join(a.out, 'min_separation.png'), dpi=150)

    summary = {}
    print(f"\n{'second-half mean':26s} {'H':>8s} {'centroid err':>13s} {'cover R':>9s} {'cover R dense':>14s} {'min sep':>8s}")
    for name, m in M.items():
        summary[name] = dict(H=half_mean(m['H']), centroid_err=half_mean(m['centroid_err']),
                             cover_radius=half_mean(m['cover_radius']),
                             cover_radius_dense=half_mean(m['cover_radius_dense']),
                             min_sep_overall=float(sep[name].min()))
        s = summary[name]
        print(f"{name:26s} {s['H']:8.4f} {s['centroid_err']:13.4f} {s['cover_radius']:9.3f} "
              f"{s['cover_radius_dense']:14.3f} {s['min_sep_overall']:8.3f}")
    u, o, l = (summary[k]['H'] for k in ['static uniform', 'oracle (knows phi)', 'learned (this run)'])
    if u > o:
        print(f"\nfraction of the uniform-to-oracle gap closed by the learned run: {(u - l) / (u - o):.2f}")
    json.dump(summary, open(os.path.join(a.out, 'summary.json'), 'w'), indent=2)
    print('saved figures and summary.json in', a.out)


if __name__ == '__main__':
    main()
