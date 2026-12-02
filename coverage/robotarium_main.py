# ===========================================================================
# Robotarium main body. build_submission.py prepends core.py and field.py to
# this file to produce ONE self-contained script (robotarium_submit.py), because
# the Robotarium server runs a single uploaded file.
# ===========================================================================
import time
import numpy as np
import rps.robotarium as robotarium
from rps.utilities.transformations import create_si_to_uni_dynamics
from rps.utilities.barrier_certificates import create_uni_barrier_certificate_with_boundary

# ---------------------------------------------------------------- parameters
N = 8
ITERATIONS = 3030            # ~100 s at TIME_STEP = 0.033 s
MODE = 'learn'               # 'learn' (submit this), or 'uniform' / 'oracle' for local baselines
SHOW_FIGURE = False          # set True to watch it locally
REAL_TIME = False            # set True to slow local runs to wall-clock time
V_SI_MAX = 0.15              # speed limit on the single-integrator command (m/s)
SENSE_N, SENSE_R = 6, 0.2    # sensing footprint: 6 samples inside a 0.2 m disc
TAU = 1.5                    # estimator memory time constant (s); short = tracks the drift
PRIOR = 10.0                  # estimator weight prior variance (see core.RFFEstimator)
NOISE = 0.05                 # assumed measurement noise std (see core.RFFEstimator)
LENGTHSCALE = 0.30           # random-feature kernel lengthscale (m)
SHOW_VORONOI = True          # local viewing only: draw regions, centroids and robot-to-centroid lines
GRID_RES = 0.05              # quadrature cell size (m). Coarser = cheaper per step.
D_FEAT = 200                 # random features. The per-step solve is O(D^3).
SOLVE_EVERY = 3              # re-solve the estimator every k steps (density changes slowly)
METRIC_EVERY = 10            # log true-field metrics every k steps (not used by the controller)
MAX_SECONDS = 150.0          # wall-clock budget: stop early and still save rather than be killed

# robots start on a spread-out grid (the simulator's initialization routine must be able to
# drive them there; a tight cluster deadlocked it)
xs = np.array([-1.2, -0.4, 0.4, 1.2])
ys = np.array([-0.5, 0.5])
init = np.array([[x, y, 0.0] for y in ys for x in xs]).T[:, :N]

r = robotarium.Robotarium(number_of_robots=N, show_figure=SHOW_FIGURE,
                          initial_conditions=init, sim_in_real_time=REAL_TIME)

# -------------------------------------------------------- algorithm objects
dom = Domain(-1.6, 1.6, -1.0, 1.0, res=GRID_RES)
est = RFFEstimator(D=D_FEAT, tau=TAU, prior=PRIOR, noise=NOISE, lengthscale=LENGTHSCALE, seed=0)
est.cache_grid(dom.Q)
xmap = ExploreMap(dom.Q)          # exploration bonus for unvisited cells
plume = PlumeField(drift=True, seed=7)       # virtual plume: robots only get noisy samples
srng = np.random.default_rng(11)

si_to_uni = create_si_to_uni_dynamics(linear_velocity_gain=1.0, angular_velocity_limit=np.pi)
barrier = create_uni_barrier_certificate_with_boundary()   # hardware-side safety layer

# ---------------------------------------------------------------- logging
log_H = np.zeros(ITERATIONS)          # true coverage cost
log_sep = np.zeros(ITERATIONS)        # minimum inter-robot distance
log_rmse = np.full(ITERATIONS, np.nan)
log_pos = np.zeros((ITERATIONS, N, 2))
log_t = np.zeros(ITERATIONS)
t0 = time.time()

# local viewing only: true plume centers (red X) and the learned density peak (blue +)
ax = getattr(r, '_axes_handle', None) if SHOW_FIGURE else None
if ax is not None:
    ax.imshow(np.zeros((1, 1)), extent=[-1.6, 1.6, -1.0, 1.0], alpha=0)   # keep axes limits
    true_pts, = ax.plot([], [], 'rx', ms=14, mew=3, zorder=5, label='true plume centers')
    est_pt, = ax.plot([], [], 'b+', ms=14, mew=3, zorder=5, label='learned peak')
    ax.legend(loc='upper right')
    if SHOW_VORONOI:
        reg_img = ax.imshow(np.zeros(dom.shape), extent=[-1.6, 1.6, -1.0, 1.0], origin='lower',
                            cmap='tab10', vmin=0, vmax=9, alpha=0.18, zorder=0, aspect='auto')
        cen_pts, = ax.plot([], [], 'o', color='limegreen', mec='k', ms=9, zorder=6, label='Voronoi centroids')
        links = [ax.plot([], [], '-', color='limegreen', lw=1.5, zorder=4)[0] for _ in range(N)]

kdone = 0
try:
  for k in range(ITERATIONS):
    t = k * r.TIME_STEP
    x = r.get_poses()                              # 3 x N  [x; y; theta]
    P = x[:2, :].T                                 # N x 2

    # robots only see noisy samples of the plume near themselves
    X = sensing_footprint(P, srng, SENSE_N, SENSE_R)
    est.update(X, plume.measure(X, t), r.TIME_STEP, solve=(k % SOLVE_EVERY == 0))
    xmap.update(P, r.TIME_STEP)
    w = xmap.density(est.predict_cached(), r.TIME_STEP)
    if MODE == 'uniform':
        w = np.ones(len(dom.Q))
    elif MODE == 'oracle':
        w = plume.value(dom.Q, t)

    C, _, labels, _ = voronoi_centroids(P, dom.Q, w, dom.dA)
    U = coverage_control(P, C, gain=1.0, vmax=V_SI_MAX)        # N x 2

    dxu = si_to_uni(U.T, x)                        # single integrator -> unicycle
    dxu = barrier(dxu, x)                          # collision + boundary safety
    r.set_velocities(np.arange(N), dxu)

    # metrics (use the true field; the robots never see it). Not used by the controller,
    # so they are evaluated on a subsampled schedule to keep the loop inside TIME_STEP.
    log_pos[k] = P
    log_t[k] = t
    log_sep[k] = min_separation(P)
    if k % METRIC_EVERY == 0:
        wt = plume.value(dom.Q, t)
        log_H[k] = voronoi_centroids(P, dom.Q, wt, dom.dA)[3]
        log_rmse[k] = np.sqrt(np.mean((est.predict_cached() - wt) ** 2))
    else:
        log_H[k] = np.nan

    if ax is not None and SHOW_VORONOI and k % 5 == 0:
        reg_img.set_data(np.asarray(labels).reshape(dom.shape))
        cen_pts.set_data(C[:, 0], C[:, 1])
        for i in range(N):
            links[i].set_data([P[i, 0], C[i, 0]], [P[i, 1], C[i, 1]])
    if ax is not None and k % 5 == 0:
        cs = np.array(plume.centers(t))
        true_pts.set_data(cs[:, 0], cs[:, 1])
        pk = dom.Q[np.argmax(est.predict_cached())]
        est_pt.set_data([pk[0]], [pk[1]])

    # print metrics to stdout as well, so results survive even if saved files are
    # not returned by the platform. Parse with: grep '^CSV' <log> > data.csv
    if k % METRIC_EVERY == 0:
        print('CSV,%d,%.3f,%.6f,%.4f,%.4f,%s' % (
            k, t, log_H[k], log_sep[k],
            log_rmse[k] if not np.isnan(log_rmse[k]) else -1.0,
            ','.join('%.4f,%.4f' % (P[i, 0], P[i, 1]) for i in range(N))), flush=True)

    kdone = k + 1
    if time.time() - t0 > MAX_SECONDS:
        print('TIME BUDGET %.0f s reached at iteration %d, stopping early' % (MAX_SECONDS, k),
              flush=True)
        break

    r.step()
except BaseException as exc:                 # killed, interrupted or crashed: still report
    print('RUN ENDED EARLY at iteration %d: %r' % (kdone, exc), flush=True)

n = max(kdone, 1)                            # only the iterations actually completed
log_H, log_sep = log_H[:n], log_sep[:n]
log_rmse, log_pos, log_t = log_rmse[:n], log_pos[:n], log_t[:n]
half = n // 2
print('=' * 62)
print('SUMMARY  N=%d  iterations=%d of %d  duration=%.1f s' % (N, n, ITERATIONS, log_t[-1]))
print('  mean H (second half)     : %.4f' % np.nanmean(log_H[half:]))
print('  mean H (whole run)       : %.4f' % np.nanmean(log_H))
print('  min separation (whole)   : %.4f m' % log_sep.min())
print('  mean separation          : %.4f m' % log_sep.mean())
print('  estimator RMSE (2nd half): %.4f' % np.nanmean(log_rmse[half:]))
print('  wall-clock time          : %.1f s' % (time.time() - t0))
print('  mean loop time           : %.1f ms  (TIME_STEP = %.1f ms)'
      % (1000 * (time.time() - t0) / n, 1000 * r.TIME_STEP))
print('=' * 62, flush=True)

try:
    np.save('coverage_H.npy', log_H)
    np.save('coverage_min_separation.npy', log_sep)
    np.save('coverage_estimator_rmse.npy', log_rmse)
    np.save('coverage_positions.npy', log_pos)
    np.save('coverage_time.npy', log_t)
except Exception as exc:
    print('could not write .npy files (%r); the CSV lines above carry the same data' % exc)
r.debug()
