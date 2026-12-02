"""
Platform-agnostic core for adaptive Voronoi coverage control.

No ROS2 or Robotarium imports here. Positions in, velocities out.
Everything works on single-integrator kinematics (p_dot = u); each
platform wrapper maps u to its own robot (unicycle, diff-drive, ...).

Pieces:
  Domain            bounded rectangle, discretised into grid cells
  voronoi_centroids discrete Voronoi cells, masses, density-weighted centroids, cost
  RFFEstimator      online density estimator (random Fourier features + recursive
                    least squares with forgetting) for an unknown, time-varying field
  coverage_control  u_i = -k (p_i - C_i), speed limited
  pairwise_cbf      minimal-change safety filter for inter-robot collision avoidance
"""
import numpy as np


# ---------------------------------------------------------------- domain
class Domain:
    def __init__(self, xmin=-1.6, xmax=1.6, ymin=-1.0, ymax=1.0, res=0.04):
        self.xmin, self.xmax, self.ymin, self.ymax = xmin, xmax, ymin, ymax
        nx = int(round((xmax - xmin) / res))
        ny = int(round((ymax - ymin) / res))
        xs = xmin + (np.arange(nx) + 0.5) * (xmax - xmin) / nx
        ys = ymin + (np.arange(ny) + 0.5) * (ymax - ymin) / ny
        X, Y = np.meshgrid(xs, ys)
        self.Q = np.column_stack([X.ravel(), Y.ravel()])      # (M, 2) cell centres
        self.dA = (xmax - xmin) * (ymax - ymin) / (nx * ny)   # cell area
        self.shape = (ny, nx)

    def clip(self, P, margin=0.0):
        P = P.copy()
        P[:, 0] = np.clip(P[:, 0], self.xmin + margin, self.xmax - margin)
        P[:, 1] = np.clip(P[:, 1], self.ymin + margin, self.ymax - margin)
        return P


# ------------------------------------------------------- voronoi centroids
def voronoi_centroids(P, Q, w, dA):
    """
    P: (N,2) robot positions, Q: (M,2) grid points, w: (M,) density at grid points.
    Returns centroids C (N,2), masses (N,), labels (M,), cost H (scalar).
      mass_i  = integral over V_i of phi
      C_i     = (integral over V_i of q phi) / mass_i
      H       = sum_i integral over V_i of |q - p_i|^2 phi
    A robot with ~zero mass keeps its own position as its target.
    """
    N = P.shape[0]
    d2 = ((Q[:, None, :] - P[None, :, :]) ** 2).sum(-1)        # (M, N)
    lab = d2.argmin(axis=1)
    mass = np.bincount(lab, weights=w, minlength=N) * dA
    mx = np.bincount(lab, weights=w * Q[:, 0], minlength=N) * dA
    my = np.bincount(lab, weights=w * Q[:, 1], minlength=N) * dA
    C = P.copy()
    ok = mass > 1e-12
    C[ok, 0] = mx[ok] / mass[ok]
    C[ok, 1] = my[ok] / mass[ok]
    H = float((w * d2[np.arange(Q.shape[0]), lab]).sum() * dA)
    return C, mass, lab, H


def coverage_cost(P, Q, w, dA):
    return voronoi_centroids(P, Q, w, dA)[3]


# ------------------------------------------------------------- estimator
class RFFEstimator:
    """
    Online estimate of an unknown scalar field phi(q, t) from noisy point measurements.

    Model:  phi_hat(q) = theta^T z(q),  z(q) = sqrt(2/D) cos(W q + b)
    (random Fourier features approximating an RBF kernel).

    Estimator: exponentially weighted ridge regression in information form,
        A <- lam * A + Z^T Z / sigma^2,   r <- lam * r + Z^T y / sigma^2
        theta = (A + I/prior)^-1 r
    This equals recursive least squares with forgetting, but is numerically stable:
    the matrix being solved is always symmetric positive definite, even with many
    clustered measurements per step.

    Forgetting is specified as a TIME constant `tau` (seconds), not a per-step factor:
        lam = exp(-dt / tau)
    so the same estimator behaves identically whatever control rate the platform runs
    at (0.05 s in the Python sim and Gazebo, 0.033 s on the Robotarium). tau=inf means
    no forgetting. A short tau is what makes the estimator TRACK a drifting field
    instead of averaging it away: measurements older than a few tau carry no weight,
    so phi_hat follows the plume, and relaxes back to the prior where nobody has
    sampled recently. tau = 1.5 s was selected by a sweep over random plumes.
    """

    def __init__(self, D=250, lengthscale=0.30, tau=1.5, noise=0.05, prior=10.0, seed=0):
        rng = np.random.default_rng(seed)
        self.D = D
        self.W = rng.normal(size=(D, 2)) / lengthscale
        self.b = rng.uniform(0, 2 * np.pi, size=D)
        self.tau = tau
        self.noise2 = noise ** 2
        self.reg = np.eye(D) / prior
        self.A = np.zeros((D, D))
        self.r = np.zeros(D)
        self.theta = np.zeros(D)
        self._Zq = None

    def features(self, X):
        return np.sqrt(2.0 / self.D) * np.cos(X @ self.W.T + self.b)

    def update(self, X, y, dt, solve=True):
        """X: (n,2) measurement locations, y: (n,) noisy measurements, dt: step length (s).
        solve=False accumulates the information only; theta keeps its previous value. The
        D x D solve is the dominant per-step cost, and the density changes slowly, so it can
        safely be re-solved every few steps on a CPU-limited platform."""
        lam = np.exp(-dt / self.tau) if np.isfinite(self.tau) else 1.0
        Z = self.features(np.atleast_2d(X))
        y = np.atleast_1d(y)
        self.A = lam * self.A + Z.T @ Z / self.noise2
        self.r = lam * self.r + Z.T @ y / self.noise2
        if solve:
            self.theta = np.linalg.solve(self.A + self.reg, self.r)

    def predict(self, X, floor=0.0):
        return np.maximum(self.features(X) @ self.theta, floor)

    def cache_grid(self, Q):
        """Precompute features on the coverage grid once (big speed-up per step)."""
        self._Zq = self.features(Q)

    def predict_cached(self):
        return self._Zq @ self.theta

    def density_cached(self, floor=0.05):
        """Positive density on the cached grid: max(mean, 0) + floor."""
        return np.maximum(self._Zq @ self.theta, 0.0) + floor

    def density(self, X, floor=0.05):
        return np.maximum(self.features(X) @ self.theta, 0.0) + floor


# ------------------------------------------------------ exploration bonus
class ExploreMap:
    """
    Tracks how recently each grid cell was visited (a forgetting count of robot presence, Gaussian
    footprint of width `width`) and turns it into an exploration bonus. Cells nobody has been near
    get extra density, so robots keep sampling where the plume could have drifted to.

        c <- lam * c + sum_i exp(-|q - p_i|^2 / (2 width^2)),   lam = exp(-dt / tau)
        density = max(mean, 0) + floor + beta * exp(-c / c0) * max(max(mean), amp_min)

    `floor` keeps the density strictly positive everywhere, so every Voronoi cell has
    non-zero mass and a well-defined centroid; that is what the convergence argument needs.

    The assembled density is finally low-pass filtered in time with constant `smooth_tau`:
        w <- a w + (1 - a) w_new,   a = exp(-dt / smooth_tau)
    A short estimator memory makes phi_hat track the drift but also makes it jitter from
    measurement noise, which the unicycle mapping turns into large angular-rate commands.
    Filtering the density (rather than the velocity) keeps the control law a pure gradient
    law on a density, and cuts the commanded turn rate by about 5x at negligible cost in
    coverage error.
    """

    def __init__(self, Q, tau=25.0, width=0.2, c0=1.0, beta=2.0, floor=0.05, amp_min=0.3,
                 smooth_tau=1.0):
        self.Q, self.tau, self.width, self.c0 = Q, tau, width, c0
        self.beta, self.floor, self.amp_min = beta, floor, amp_min
        self.smooth_tau, self.w = smooth_tau, None
        self.c = np.zeros(len(Q))

    def update(self, P, dt):
        lam = np.exp(-dt / self.tau) if np.isfinite(self.tau) else 1.0
        d2 = ((self.Q[:, None, :] - P[None, :, :]) ** 2).sum(2)
        self.c = lam * self.c + np.exp(-d2 / (2 * self.width ** 2)).sum(1)

    def density(self, mean, dt):
        mean = np.maximum(mean, 0.0)
        w = mean + self.floor + self.beta * np.exp(-self.c / self.c0) * max(mean.max(), self.amp_min)
        if self.smooth_tau > 0:
            a = np.exp(-dt / self.smooth_tau)
            self.w = w if self.w is None else a * self.w + (1 - a) * w
            w = self.w
        return w


# --------------------------------------------------------------- sensing
def sensing_footprint(P, rng, n_samples=6, radius=0.2):
    """
    Sensing model: each robot reads the field at its own position plus
    (n_samples - 1) points drawn uniformly in a disc of radius `radius`
    around it (a short-range scan). Returns an (N*n_samples, 2) array.
    """
    N = P.shape[0]
    pts = [P]
    for _ in range(n_samples - 1):
        r = radius * np.sqrt(rng.uniform(size=N))
        a = rng.uniform(0, 2 * np.pi, size=N)
        pts.append(P + np.column_stack([r * np.cos(a), r * np.sin(a)]))
    return np.vstack(pts)


# --------------------------------------------------------------- control
def coverage_control(P, C, gain=1.0, vmax=0.15):
    """u_i = -gain (p_i - C_i), norm clipped to vmax. P, C: (N,2). Returns (N,2)."""
    U = -gain * (P - C)
    n = np.linalg.norm(U, axis=1, keepdims=True)
    scale = np.minimum(1.0, vmax / np.maximum(n, 1e-12))
    return U * scale


def pairwise_cbf(P, U, d_safe=0.15, gamma=5.0, vmax=0.2, iters=20):
    """
    Safety filter, single integrator. Enforces for every pair (i,j)
        d/dt h_ij >= -gamma h_ij,   h_ij = |p_i - p_j|^2 - d_safe^2
    by sequentially projecting velocities onto each violated half-space
    (equal split between the two robots), then limiting speed.
    Not a full QP but converges for a handful of robots and is cheap.

    The speed limit is applied as a SINGLE scale factor common to all robots, not
    per robot. That matters: if u satisfies a@(u_i - u_j) >= -gamma h and every
    velocity is scaled by the same alpha in [0,1], then
        a@(alpha u_i - alpha u_j) + gamma h = alpha (a@(u_i-u_j) + gamma h)
                                              + (1 - alpha) gamma h  >=  0,
    so the constraint still holds. Scaling robots by DIFFERENT factors breaks this
    and can push a pair back into collision, which would invalidate the invariance
    argument. u = 0 is always feasible, so a common scale can never make it infeasible.
    P, U: (N,2). Returns filtered U (N,2).
    """
    U = U.copy()
    N = P.shape[0]
    for _ in range(iters):
        changed = False
        for i in range(N):
            for j in range(i + 1, N):
                dp = P[i] - P[j]
                h = dp @ dp - d_safe ** 2
                a = 2.0 * dp                       # grad_{p_i} h ; grad_{p_j} h = -a
                lhs = a @ (U[i] - U[j])
                rhs = -gamma * h
                if lhs < rhs - 1e-9:
                    corr = (rhs - lhs) / (2.0 * (a @ a) + 1e-12)
                    U[i] += corr * a
                    U[j] -= corr * a
                    changed = True
        if not changed:
            break
    nmax = float(np.max(np.linalg.norm(U, axis=1)))
    return U * min(1.0, vmax / max(nmax, 1e-12))


def min_separation(P):
    N = P.shape[0]
    if N < 2:
        return np.inf
    d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    return float(d[np.triu_indices(N, 1)].min())
