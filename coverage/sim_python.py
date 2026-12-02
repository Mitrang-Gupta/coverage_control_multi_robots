"""
Base Python simulation (single-integrator robots) for the report's Section IV.

Experiments
  1  static known density      -> cost H(t) decreases, robots reach a centroidal Voronoi config
  2  drifting plume, unknown   -> online estimator + coverage tracks the plume; compared with
                                  uniform coverage (no learning) and an oracle (knows the field)
  3  static unknown field      -> estimator error and cost vs time
  5  safety filter on/off      -> disturbance stress test (common-goal pull), minimum inter-robot distance

Sensing model for learning runs: each robot reads the field at its own position plus 5 more
points inside a 0.2 m disc around it, every step, with Gaussian noise (sigma 0.02).

Run:  python3 sim_python.py     (writes results/*.png, results/*.npz, results/exp2.gif)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from core import (Domain, ExploreMap, voronoi_centroids, RFFEstimator, coverage_control,
                  pairwise_cbf, min_separation, sensing_footprint)
from field import PlumeField

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

DT = 0.05
VMAX = 0.15
D_SAFE = 0.15
SENSE_N, SENSE_R = 6, 0.2


def init_positions(N, seed, region=((-1.5, -0.9), (-0.5, -0.2))):
    """Random start, clustered in the lower-left so the robots must spread."""
    rng = np.random.default_rng(seed)
    lo, hi = np.array(region[0]), np.array(region[1])
    P = []
    while len(P) < N:
        p = rng.uniform(lo, hi)
        if all(np.linalg.norm(p - q) > D_SAFE + 0.03 for q in P):
            P.append(p)
    return np.array(P)


# ------------------------------------------------------------------ exp 1
def exp1_static_known(N=8, T=120.0, seed=0):
    D = Domain()
    f = PlumeField(drift=False)
    w = f.value(D.Q, 0.0)
    P = init_positions(N, seed)
    steps = int(T / DT)
    H = np.zeros(steps)
    dist = np.zeros(steps)
    for k in range(steps):
        C, _, _, H[k] = voronoi_centroids(P, D.Q, w, D.dA)
        dist[k] = np.linalg.norm(P - C, axis=1).mean()
        U = pairwise_cbf(P, coverage_control(P, C, 1.0, VMAX), D_SAFE, vmax=VMAX)
        P = D.clip(P + DT * U, margin=0.055)
    C, _, lab, _ = voronoi_centroids(P, D.Q, w, D.dA)
    np.savez(os.path.join(OUT, "exp1.npz"), H=H, dist=dist, P=P)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    t = np.arange(steps) * DT
    ax[0].plot(t, H); ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("coverage cost H")
    ax[0].set_title("Exp 1: cost H(t), static known density")
    ax[1].semilogy(t, np.maximum(dist, 1e-12)); ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("mean |p_i - C_i| (m)"); ax[1].set_title("Distance to cell centroid")
    ax[2].imshow(w.reshape(D.shape), origin="lower", extent=[D.xmin, D.xmax, D.ymin, D.ymax], cmap="YlOrRd")
    ax[2].contour(lab.reshape(D.shape) * 1.0, levels=np.arange(N) + 0.5, origin="lower",
                  extent=[D.xmin, D.xmax, D.ymin, D.ymax], colors="k", linewidths=0.6)
    ax[2].plot(P[:, 0], P[:, 1], "bo"); ax[2].set_title("Final configuration (density + Voronoi cells)")
    ax[2].set_aspect("equal")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp1_static_known.png"), dpi=130); plt.close(fig)
    return H, dist


# ------------------------------------------------------------------ exp 2
def run_tracking(N=8, T=150.0, seed=0, mode="learn", record=False, tau=1.5, use_cbf=True):
    """mode: 'learn' (online estimate), 'uniform' (no learning), 'oracle' (true field known)."""
    D = Domain()
    f = PlumeField(drift=True, seed=7)
    est = RFFEstimator(seed=0, tau=tau)
    est.cache_grid(D.Q)
    xmap = ExploreMap(D.Q)
    srng = np.random.default_rng(11)
    P = init_positions(N, seed)
    steps = int(T / DT)
    Htrue = np.zeros(steps); rmse = np.full(steps, np.nan); msep = np.zeros(steps)
    frames = []
    for k in range(steps):
        t = k * DT
        wt = f.value(D.Q, t)                              # truth, used for metrics (and oracle)
        if mode == "learn":
            X = sensing_footprint(P, srng, SENSE_N, SENSE_R)
            est.update(X, f.measure(X, t), DT)
            xmap.update(P, DT)
            w = xmap.density(est.predict_cached(), DT)
        elif mode == "oracle":
            w = wt
        else:
            w = np.ones(D.Q.shape[0])
        C, _, lab, _ = voronoi_centroids(P, D.Q, w, D.dA)
        U = coverage_control(P, C, 1.0, VMAX)
        if use_cbf:
            U = pairwise_cbf(P, U, D_SAFE, vmax=VMAX)
        Htrue[k] = voronoi_centroids(P, D.Q, wt, D.dA)[3]
        msep[k] = min_separation(P)
        if k % 10 == 0 and mode == "learn":
            rmse[k] = np.sqrt(np.mean((est.predict_cached() - wt) ** 2))
        if record and k % 10 == 0:
            frames.append((t, P.copy(), lab.copy(), wt.copy(), w.copy(), f.centers(t)))
        P = D.clip(P + DT * U, margin=0.055)
    return dict(D=D, Htrue=Htrue, rmse=rmse, msep=msep, frames=frames)


def exp2_tracking(N=8, T=150.0):
    learn = run_tracking(N, T, mode="learn", record=True)
    base = run_tracking(N, T, mode="uniform")
    orac = run_tracking(N, T, mode="oracle")
    steps = len(learn["Htrue"]); t = np.arange(steps) * DT
    np.savez(os.path.join(OUT, "exp2.npz"), H_learn=learn["Htrue"], H_base=base["Htrue"],
             H_oracle=orac["Htrue"], rmse=learn["rmse"], msep=learn["msep"])

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(t, base["Htrue"], label="uniform coverage (no learning)")
    ax[0].plot(t, learn["Htrue"], label="online learning + coverage")
    ax[0].plot(t, orac["Htrue"], label="oracle (knows true field)", ls="--")
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("true cost H(t)")
    ax[0].set_title("Exp 2: tracking a drifting plume"); ax[0].legend(fontsize=8)
    ok = ~np.isnan(learn["rmse"])
    ax[1].plot(t[ok], learn["rmse"][ok]); ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("density RMSE"); ax[1].set_title("Estimator error vs time")
    ax[2].plot(t, learn["msep"]); ax[2].axhline(D_SAFE, ls="--", c="r", label="d_safe")
    ax[2].set_xlabel("time (s)"); ax[2].set_ylabel("min separation (m)")
    ax[2].set_title("Minimum inter-robot distance"); ax[2].legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp2_tracking.png"), dpi=130); plt.close(fig)

    D = learn["D"]; fr = learn["frames"]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ext = [D.xmin, D.xmax, D.ymin, D.ymax]
    im = ax.imshow(fr[0][3].reshape(D.shape), origin="lower", extent=ext, cmap="YlOrRd", vmin=0, vmax=1.1)
    sc, = ax.plot([], [], "bo", ms=7)
    cen, = ax.plot([], [], "kx", ms=8)
    title = ax.set_title("")
    ax.set_aspect("equal")

    def upd(i):
        t_, P_, lab_, wt_, w_, cs = fr[i]
        im.set_data(wt_.reshape(D.shape))
        sc.set_data(P_[:, 0], P_[:, 1])
        cen.set_data([c[0] for c in cs], [c[1] for c in cs])
        title.set_text(f"t = {t_:5.1f} s   (heat: true plume, blue: robots, x: plume centres)")
        return im, sc, cen, title
    FuncAnimation(fig, upd, frames=len(fr), blit=False).save(
        os.path.join(OUT, "exp2.gif"), writer=PillowWriter(fps=12))
    plt.close(fig)
    return learn, base, orac


# ------------------------------------------------------------------ exp 3
def exp3_static_unknown(N=8, T=120.0):
    """
    Static but unknown field, using the DEPLOYED estimator settings.

    Reports two errors, because the global one is misleading: with 8 robots and a 0.2 m
    sensing radius the team only ever samples a small part of the arena, so most grid
    cells carry no data and the global RMSE is dominated by never-observed regions.
    The observed-region RMSE (cells that some robot has passed within SENSE_R of) is the
    one that says whether the estimator actually learns what it can see.
    """
    D = Domain(); f = PlumeField(drift=False, seed=7)
    est = RFFEstimator(seed=0); est.cache_grid(D.Q)
    xmap = ExploreMap(D.Q)
    srng = np.random.default_rng(11)
    P = init_positions(N, 0)
    steps = int(T / DT)
    rmse = np.full(steps, np.nan); rmse_obs = np.full(steps, np.nan)
    H = np.zeros(steps); frac = np.zeros(steps)
    wt = f.value(D.Q, 0.0)
    seen = np.zeros(len(D.Q), dtype=bool)
    for k in range(steps):
        d2 = ((D.Q[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        seen |= (d2.min(1) <= SENSE_R ** 2)
        X = sensing_footprint(P, srng, SENSE_N, SENSE_R)
        est.update(X, f.measure(X, 0.0), DT)
        xmap.update(P, DT)
        w = xmap.density(est.predict_cached(), DT)
        C, _, _, _ = voronoi_centroids(P, D.Q, w, D.dA)
        H[k] = voronoi_centroids(P, D.Q, wt, D.dA)[3]
        frac[k] = seen.mean()
        if k % 10 == 0:
            e = est.predict_cached() - wt
            rmse[k] = np.sqrt(np.mean(e ** 2))
            rmse_obs[k] = np.sqrt(np.mean(e[seen] ** 2)) if seen.any() else np.nan
        U = pairwise_cbf(P, coverage_control(P, C, 1.0, VMAX), D_SAFE, vmax=VMAX)
        P = D.clip(P + DT * U, margin=0.055)
    Pr = init_positions(N, 0)                       # reference: Lloyd with the true density
    for _ in range(600):
        Pr, _, _, Hr = voronoi_centroids(Pr, D.Q, wt, D.dA)
    t = np.arange(steps) * DT; ok = ~np.isnan(rmse)
    np.savez(os.path.join(OUT, "exp3.npz"), rmse=rmse, rmse_obs=rmse_obs, H=H, H_ref=Hr, seen_frac=frac)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(t[ok], rmse[ok], label="whole arena")
    ax[0].plot(t[ok], rmse_obs[ok], label="observed region only")
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("density RMSE"); ax[0].legend()
    ax[0].set_title("Exp 3: estimating an unknown static field")
    ax[1].plot(t, 100 * frac); ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("% of arena ever sensed"); ax[1].set_title("Sensing coverage of the arena")
    ax[2].plot(t, H, label="learned-density coverage")
    ax[2].axhline(Hr, ls="--", c="g", label="Lloyd with true density")
    ax[2].set_xlabel("time (s)"); ax[2].set_ylabel("true cost H"); ax[2].legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp3_static_unknown.png"), dpi=130); plt.close(fig)
    print("[exp3] global RMSE: %.3f -> %.3f | observed-region RMSE: %.3f -> %.3f | "
          "arena ever sensed: %.0f%% | H final %.4f vs ref %.4f"
          % (rmse[ok][0], rmse[ok][-1], rmse_obs[ok][0], rmse_obs[ok][-1],
             100 * frac[-1], H[-1], Hr))
    return rmse, H, Hr


# ------------------------------------------------------------------ exp 4
def exp4_memory_tradeoff(N=8, T=120.0, taus=(1.5, 10.0, 60.0, np.inf)):
    """
    Why the deployed estimator uses a SHORT memory (tau = 1.5 s).

    Sweeps the estimator memory time constant over the two regimes:
      static field  -> accuracy of the map in the region the robots actually sensed
      drifting field-> true coverage cost H (what the mission is scored on)
    Long memory builds the better map; short memory gives the better coverage of a
    field that moves. The mission metric is H, so the design picks short memory.
    """
    D = Domain()
    stat = PlumeField(drift=False, seed=7)
    wt = stat.value(D.Q, 0.0)
    out = []
    for tau in taus:
        est = RFFEstimator(seed=0, tau=tau); est.cache_grid(D.Q)
        xmap = ExploreMap(D.Q); srng = np.random.default_rng(11)
        P = init_positions(N, 0); seen = np.zeros(len(D.Q), dtype=bool)
        for k in range(int(T / DT)):
            d2 = ((D.Q[:, None, :] - P[None, :, :]) ** 2).sum(-1)
            seen |= (d2.min(1) <= SENSE_R ** 2)
            X = sensing_footprint(P, srng, SENSE_N, SENSE_R)
            est.update(X, stat.measure(X, 0.0), DT); xmap.update(P, DT)
            C, _, _, _ = voronoi_centroids(P, D.Q, xmap.density(est.predict_cached(), DT), D.dA)
            P = D.clip(P + DT * pairwise_cbf(P, coverage_control(P, C, 1.0, VMAX),
                                             D_SAFE, vmax=VMAX), margin=0.055)
        e = est.predict_cached() - wt
        obs = float(np.sqrt(np.mean(e[seen] ** 2)))
        Hs = [run_tracking(N, T, seed=s, mode="learn", tau=tau)["Htrue"] for s in (1, 2, 3)]
        Hd = float(np.mean([h[len(h) // 2:].mean() for h in Hs]))
        out.append((tau, obs, Hd))
        print(f"[exp4] tau={tau:6.1f} s   static observed-region RMSE={obs:.3f}   drifting H={Hd:.4f}")
    base = [run_tracking(N, T, seed=s, mode=m)["Htrue"] for s in (1, 2, 3) for m in ("uniform",)]
    Hu = float(np.mean([h[len(h) // 2:].mean() for h in base]))
    np.savez(os.path.join(OUT, "exp4.npz"), tau=[o[0] for o in out],
             rmse_obs=[o[1] for o in out], H=[o[2] for o in out], H_uniform=Hu)
    lbl = [("inf" if not np.isfinite(t) else f"{t:g}") for t, _, _ in out]
    x = np.arange(len(out))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(x, [o[1] for o in out], color="tab:blue"); ax[0].set_xticks(x); ax[0].set_xticklabels(lbl)
    ax[0].set_xlabel("estimator memory tau (s)"); ax[0].set_ylabel("observed-region RMSE")
    ax[0].set_title("Static field: longer memory maps better")
    ax[1].bar(x, [o[2] for o in out], color="tab:orange"); ax[1].set_xticks(x); ax[1].set_xticklabels(lbl)
    ax[1].axhline(Hu, ls="--", c="r", label="uniform coverage")
    ax[1].set_xlabel("estimator memory tau (s)"); ax[1].set_ylabel("true cost H (2nd half)")
    ax[1].set_title("Drifting plume: shorter memory covers better"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp4_memory_tradeoff.png"), dpi=130); plt.close(fig)
    return out


# ------------------------------------------------------------------ exp 5
def exp5_safety(N=8, T=80.0):
    """
    Stress test with an injected disturbance. On its own the Voronoi coverage law keeps
    robots in separate cells, so robots rarely get close. Here every robot additionally
    receives an unmodelled pull toward one shared point (stand-in for a second task, a
    tracking error or a bad command). Run with and without the pairwise safety filter.
    """
    D = Domain()
    f = PlumeField(drift=False)
    w = f.value(D.Q, 0.0)
    goal = np.array([0.3, 0.1])
    res = {}
    for name, cbf in (("with filter", True), ("no filter", False)):
        P = init_positions(N, 3, region=((-1.4, -0.8), (1.4, 0.8)))
        steps = int(T / DT); ms = np.zeros(steps)
        for k in range(steps):
            C, _, _, _ = voronoi_centroids(P, D.Q, w, D.dA)
            U = coverage_control(P, C, 1.0, VMAX) + 1.5 * (goal - P)   # disturbance toward shared goal
            n = np.linalg.norm(U, axis=1, keepdims=True)
            U = U * np.minimum(1.0, VMAX / np.maximum(n, 1e-12))
            if cbf:
                U = pairwise_cbf(P, U, D_SAFE, vmax=VMAX)
            ms[k] = min_separation(P)
            P = D.clip(P + DT * U, margin=0.055)
        res[name] = ms
    t = np.arange(len(res["no filter"])) * DT
    np.savez(os.path.join(OUT, "exp5.npz"), on=res["with filter"], off=res["no filter"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, res["no filter"], label="no safety filter"); ax.plot(t, res["with filter"], label="with safety filter")
    ax.axhline(D_SAFE, ls="--", c="r", label="d_safe"); ax.set_xlabel("time (s)")
    ax.set_ylabel("min separation (m)"); ax.set_title("Exp 5: safety filter under a common-goal disturbance"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp5_safety.png"), dpi=130); plt.close(fig)
    return res["with filter"].min(), res["no filter"].min()


# ------------------------------------------------- exp 2, several start seeds
def _seed_job(args):
    seed, mode = args
    r = run_tracking(8, 100.0, seed=seed, mode=mode)
    return seed, mode, float(r["Htrue"][len(r["Htrue"]) // 2:].mean())


def exp2_seeds(seeds=(1, 2, 3)):
    """Second-half mean true cost for learning / uniform / oracle over several random starts."""
    from multiprocessing import Pool
    jobs = [(s, m) for s in seeds for m in ("learn", "uniform", "oracle")]
    with Pool(2) as p:
        out = p.map(_seed_job, jobs)
    tab = {m: np.array([v for (s, mm, v) in out if mm == m]) for m in ("learn", "uniform", "oracle")}
    np.savez(os.path.join(OUT, "exp2_seeds.npz"), **tab)
    return tab


if __name__ == "__main__":
    H, dist = exp1_static_known()
    print(f"[exp1] H: {H[0]:.4f} -> {H[-1]:.4f}   mean dist to centroid: {dist[0]:.4f} -> {dist[-1]:.2e}")
    learn, base, orac = exp2_tracking()
    s = slice(len(learn['Htrue']) // 2, None)
    print(f"[exp2] mean true H over 2nd half: learning {learn['Htrue'][s].mean():.4f} | "
          f"uniform {base['Htrue'][s].mean():.4f} | oracle {orac['Htrue'][s].mean():.4f}")
    print(f"[exp2] estimator RMSE (last 60 samples): {np.nanmean(learn['rmse'][-60:]):.4f}")
    exp3_static_unknown()
    exp4_memory_tradeoff()
    mon, moff = exp5_safety()
    print(f"[exp5] min separation: with filter {mon:.3f} m, without {moff:.3f} m (d_safe={D_SAFE})")
    tab = exp2_seeds()
    for m, v in tab.items():
        print(f"[exp2 seeds 1-3] {m:8s} mean H = {v.mean():.4f}  (per seed: {np.round(v, 4).tolist()})")
