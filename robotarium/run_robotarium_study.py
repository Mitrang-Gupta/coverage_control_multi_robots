"""
Reproduce the Robotarium-simulator results for the adaptive coverage project.

Runs robotarium_submit.py through the official Robotarium Python simulator in each of
three modes and writes the comparison plot and numbers used in the report:

    learn    the submitted controller: learns the unknown drifting plume online
    uniform  baseline, never learns (density = 1 everywhere)
    oracle   upper bound, knows the true plume at every instant

Usage
    pip install -e <path to robotarium_python_simulator>     # once
    python3 run_robotarium_study.py                          # all three modes (~8 min)
    python3 run_robotarium_study.py --modes learn            # just the submitted run
    python3 run_robotarium_study.py --out myresults

Needs robotarium_submit.py, numpy and matplotlib. Nothing else from the project.
"""
import argparse, os, re, shutil, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUBMIT = os.path.join(HERE, 'robotarium_submit.py')
FILES = ['coverage_H.npy', 'coverage_min_separation.npy', 'coverage_estimator_rmse.npy',
         'coverage_positions.npy', 'coverage_time.npy']


def check():
    if not os.path.exists(SUBMIT):
        sys.exit(f'robotarium_submit.py not found next to this script ({HERE})')
    try:
        import rps.robotarium                     # noqa: F401
    except ImportError:
        sys.exit('The Robotarium simulator is not installed. Get it with:\n'
                 '  git clone https://github.com/robotarium/robotarium_python_simulator\n'
                 '  pip install -e robotarium_python_simulator')


def run_mode(mode, outdir):
    """Run robotarium_submit.py with MODE forced to `mode`, in its own folder."""
    d = os.path.join(outdir, mode)
    os.makedirs(d, exist_ok=True)
    src = open(SUBMIT).read()
    src, n = re.subn(r"^MODE = '[a-z]+'", f"MODE = '{mode}'", src, count=1, flags=re.M)
    if n != 1:
        sys.exit('could not find the MODE line in robotarium_submit.py')
    src = re.sub(r'^SHOW_FIGURE = True', 'SHOW_FIGURE = False', src, count=1, flags=re.M)
    src = re.sub(r'^REAL_TIME = True', 'REAL_TIME = False', src, count=1, flags=re.M)
    run_py = os.path.join(d, 'run.py')
    open(run_py, 'w').write(src)

    print(f'  running mode={mode} ...', end=' ', flush=True)
    t0 = time.time()
    env = dict(os.environ, MPLBACKEND='Agg')
    p = subprocess.run([sys.executable, 'run.py'], cwd=d, env=env,
                       capture_output=True, text=True)
    log = (p.stdout or '') + (p.stderr or '')
    open(os.path.join(d, 'simulator_output.txt'), 'w').write(log)
    if p.returncode != 0 or not os.path.exists(os.path.join(d, 'coverage_H.npy')):
        print('FAILED')
        print(log[-2000:])
        sys.exit(f'mode={mode} did not finish; see {d}/simulator_output.txt')
    print(f'done in {time.time() - t0:.0f} s')
    for line in log.splitlines():
        if 'actuator limits' in line or 'No hard errors' in line:
            print('     ', line.strip())
    return d


def load(d):
    return {f[9:-4]: np.load(os.path.join(d, f)) for f in FILES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modes', nargs='+', default=['learn', 'uniform', 'oracle'],
                    choices=['learn', 'uniform', 'oracle'])
    ap.add_argument('--out', default=os.path.join(HERE, 'robotarium_study'))
    a = ap.parse_args()
    check()
    os.makedirs(a.out, exist_ok=True)
    print(f'Robotarium simulator study -> {a.out}')

    data = {}
    for m in a.modes:
        data[m] = load(run_mode(m, a.out))

    H2 = {m: float(d['H'][len(d['H']) // 2:].mean()) for m, d in data.items()}
    sep = {m: float(d['min_separation'].min()) for m, d in data.items()}
    print(f"\n{'mode':10s} {'mean H (2nd half)':>18s} {'min separation (m)':>20s}")
    for m in a.modes:
        print(f'{m:10s} {H2[m]:18.4f} {sep[m]:20.3f}')
    if {'learn', 'uniform', 'oracle'} <= set(H2):
        gap = (H2['uniform'] - H2['learn']) / (H2['uniform'] - H2['oracle'])
        print(f'\nfraction of the uniform-to-oracle gap closed by the learned controller: {gap:.2f}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = {'learn': 'tab:blue', 'uniform': 'tab:red', 'oracle': 'tab:green'}
    lbl = {'learn': 'online learning (submitted)', 'uniform': 'uniform, no learning',
           'oracle': 'oracle, knows the plume'}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for m in a.modes:
        d = data[m]
        ax[0].plot(d['time'], d['H'], color=col[m], label=lbl[m], lw=1)
        ax[1].plot(d['time'], d['min_separation'], color=col[m], label=lbl[m], lw=1)
    ax[0].set_xlabel('time (s)'); ax[0].set_ylabel('true coverage cost H')
    ax[0].set_title('Coverage cost on the Robotarium simulator'); ax[0].legend(fontsize=8)
    ax[1].axhline(0.15, ls='--', c='k', lw=1, label='d_safe = 0.15 m')
    ax[1].axhline(0.11, ls=':', c='gray', lw=1, label='robot diameter 0.11 m')
    ax[1].set_xlabel('time (s)'); ax[1].set_ylabel('min inter-robot distance (m)')
    ax[1].set_title('Safety'); ax[1].legend(fontsize=8)
    if 'learn' in data:
        rm = data['learn']['estimator_rmse']; tt = data['learn']['time']
        ok = ~np.isnan(rm)
        ax[2].plot(tt[ok], rm[ok], color='tab:blue')
        ax[2].set_xlabel('time (s)'); ax[2].set_ylabel('density RMSE')
        ax[2].set_title('Estimator error (whole arena)')
    fig.tight_layout()
    png = os.path.join(a.out, 'robotarium_simulator_results.png')
    fig.savefig(png, dpi=150)
    np.savez(os.path.join(a.out, 'robotarium_study.npz'),
             **{f'{m}_{k}': v for m, d in data.items() for k, v in d.items()})
    print(f'\nsaved {png}')
    print(f'saved {os.path.join(a.out, "robotarium_study.npz")}')
    print('per-run simulator output is in <mode>/simulator_output.txt')


if __name__ == '__main__':
    main()
