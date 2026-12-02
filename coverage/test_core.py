import numpy as np
from core import (Domain, voronoi_centroids, RFFEstimator, coverage_control,
                  pairwise_cbf, min_separation)
from field import PlumeField


def test_single_robot_uniform_centroid_is_domain_center():
    D = Domain()
    w = np.ones(D.Q.shape[0])
    C, m, lab, H = voronoi_centroids(np.array([[0.3, -0.2]]), D.Q, w, D.dA)
    assert np.allclose(C[0], [0.0, 0.0], atol=1e-9)
    assert abs(m[0] - 3.2 * 2.0) < 1e-9


def test_masses_sum_to_total_mass():
    D = Domain()
    f = PlumeField(drift=False)
    w = f.value(D.Q, 0.0)
    P = np.random.default_rng(0).uniform([-1.5, -0.9], [1.5, 0.9], size=(6, 2))
    _, m, _, _ = voronoi_centroids(P, D.Q, w, D.dA)
    assert abs(m.sum() - w.sum() * D.dA) < 1e-9


def test_lloyd_cost_is_nonincreasing_static_density():
    D = Domain()
    f = PlumeField(drift=False)
    w = f.value(D.Q, 0.0)
    P = np.random.default_rng(1).uniform([-1.5, -0.9], [1.5, 0.9], size=(8, 2))
    Hs = []
    for _ in range(60):
        C, _, _, H = voronoi_centroids(P, D.Q, w, D.dA)
        Hs.append(H)
        P = C                              # full Lloyd step
    Hs = np.array(Hs)
    assert np.all(np.diff(Hs) <= 1e-9)
    assert Hs[-1] < 0.6 * Hs[0]


def test_gradient_flow_converges_to_centroidal_configuration():
    D = Domain()
    f = PlumeField(drift=False)
    w = f.value(D.Q, 0.0)
    P = np.random.default_rng(2).uniform([-1.5, -0.9], [1.5, 0.9], size=(6, 2))
    dt = 0.1
    for _ in range(3000):
        C, _, _, _ = voronoi_centroids(P, D.Q, w, D.dA)
        P = P + dt * coverage_control(P, C, gain=1.0, vmax=0.3)
    C, _, _, _ = voronoi_centroids(P, D.Q, w, D.dA)
    assert np.linalg.norm(P - C, axis=1).max() < 5e-3


def test_estimator_learns_static_field():
    D = Domain()
    f = PlumeField(drift=False, seed=3)
    est = RFFEstimator(seed=0, tau=np.inf)
    rng = np.random.default_rng(4)
    for _ in range(400):
        X = rng.uniform([-1.6, -1.0], [1.6, 1.0], size=(8, 2))
        est.update(X, f.measure(X, 0.0, noise=0.02), 0.05)
    truth = f.value(D.Q, 0.0)
    pred = est.predict(D.Q)
    rmse = np.sqrt(np.mean((pred - truth) ** 2))
    assert rmse < 0.05, rmse


def test_cbf_keeps_head_on_robots_apart():
    P = np.array([[-0.3, 0.0], [0.3, 0.0]])
    dt = 0.05
    d_safe = 0.15
    for _ in range(400):
        U = np.array([[0.2, 0.0], [-0.2, 0.0]])       # drive straight at each other
        U = pairwise_cbf(P, U, d_safe=d_safe, gamma=5.0)
        P = P + dt * U
    assert min_separation(P) >= d_safe - 1e-3


def test_explore_map_boosts_unvisited_cells():
    from core import ExploreMap
    D = Domain()
    xm = ExploreMap(D.Q)
    P = np.array([[-1.0, 0.0]])
    for _ in range(200):
        xm.update(P, 0.05)
    w = xm.density(np.zeros(len(D.Q)), 0.05)
    near = np.argmin(np.linalg.norm(D.Q - P[0], axis=1))
    far = np.argmin(np.linalg.norm(D.Q - np.array([1.2, 0.0]), axis=1))
    assert w[far] > 3 * w[near]


def test_cbf_constraint_survives_speed_limiting():
    """The returned velocities must satisfy the barrier condition AFTER the speed limit."""
    from core import pairwise_cbf
    rng = np.random.default_rng(3)
    d_safe, gamma, vmax = 0.15, 5.0, 0.2
    for _ in range(200):
        P = rng.uniform(-1.0, 1.0, size=(5, 2))
        if min_separation(P) < d_safe:
            continue
        U = rng.normal(0, 1.5, size=(5, 2))          # large, so the speed limit bites
        Uf = pairwise_cbf(P, U, d_safe, gamma, vmax)
        assert np.all(np.linalg.norm(Uf, axis=1) <= vmax + 1e-9)
        for i in range(5):
            for j in range(i + 1, 5):
                dp = P[i] - P[j]
                h = dp @ dp - d_safe ** 2
                assert 2 * dp @ (Uf[i] - Uf[j]) + gamma * h >= -1e-7
