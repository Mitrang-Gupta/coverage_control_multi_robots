"""
Virtual pollutant plume used as the 'true' density in every platform.
phi(q, t) = baseline + sum_k A_k exp(-|q - c_k(t)|^2 / (2 s_k^2))
Centres drift on slow Lissajous paths, so the field is time-varying.
Robots never see this function directly: they only get noisy point
measurements near themselves (see measure()).
"""
import numpy as np


class PlumeField:
    def __init__(self, drift=True, baseline=0.05, seed=1, blobs=None):
        self.baseline = baseline
        self.drift = drift
        self.rng = np.random.default_rng(seed)
        # amplitude A, width s, start centre c0, motion amplitude amp, periods (s), phases
        self.blobs = blobs if blobs is not None else [
            dict(A=1.0, s=0.22, c0=(0.0, 0.0), amp=(0.9, 0.5), per=(140.0, 100.0), ph=(0.0, 0.0)),
            dict(A=0.6, s=0.18, c0=(-0.6, 0.2), amp=(0.4, 0.3), per=(90.0, 120.0), ph=(1.0, 2.0)),
        ]

    def centers(self, t):
        out = []
        for b in self.blobs:
            if self.drift:
                cx = b['c0'][0] + b['amp'][0] * np.sin(2 * np.pi * t / b['per'][0] + b['ph'][0])
                cy = b['c0'][1] + b['amp'][1] * np.cos(2 * np.pi * t / b['per'][1] + b['ph'][1])
            else:
                cx, cy = b['c0']
            out.append((cx, cy))
        return out

    def value(self, X, t):
        X = np.atleast_2d(X)
        v = np.full(X.shape[0], self.baseline)
        for b, (cx, cy) in zip(self.blobs, self.centers(t)):
            d2 = (X[:, 0] - cx) ** 2 + (X[:, 1] - cy) ** 2
            v += b['A'] * np.exp(-d2 / (2 * b['s'] ** 2))
        return v

    def measure(self, X, t, noise=0.02):
        X = np.atleast_2d(X)
        return self.value(X, t) + noise * self.rng.normal(size=X.shape[0])
