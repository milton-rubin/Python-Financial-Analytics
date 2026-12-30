"""Gaussian hidden Markov model with diagonal covariance, written from scratch.

Use :meth:`GaussianHMM.filter` for trading or monitoring: it conditions only on
the past. Smoothed probabilities look ahead and are used only inside EM.
"""

import numpy as np


class GaussianHMM:
    def __init__(self, n_states=2, max_iter=100, tol=1e-6, var_floor=1e-6):
        if n_states < 2:
            raise ValueError("need at least two states")
        self.n_states, self.max_iter, self.tol, self.var_floor = n_states, max_iter, tol, var_floor

    def fit(self, x):
        x = self._as_2d(x)
        if len(x) < 10 * self.n_states:
            raise ValueError("too few observations")
        k = self.n_states
        self.center_, self.scale_ = x.mean(0), x.std(0)
        self.scale_[self.scale_ == 0] = 1.0
        z = (x - self.center_) / self.scale_
        groups = np.array_split(np.argsort(np.abs(z).sum(1)), k)     # calm to turbulent
        self.means_ = np.array([z[g].mean(0) for g in groups])
        self.vars_ = np.array([z[g].var(0) + 0.1 for g in groups])
        self.trans_ = np.full((k, k), 0.05 / (k - 1))
        np.fill_diagonal(self.trans_, 0.95)
        self.start_ = np.full(k, 1 / k)
        previous = -np.inf
        self.history_ = []
        for _ in range(self.max_iter):
            emission, shift = self._emission(z)
            alpha, scale = self._forward(emission)
            beta = np.ones_like(alpha)
            for t in range(len(z) - 2, -1, -1):
                beta[t] = self.trans_ @ (emission[t + 1] * beta[t + 1]) / scale[t + 1]
            gamma = alpha * beta
            gamma /= gamma.sum(1, keepdims=True)
            xi = self.trans_ * (alpha[:-1].T @ (emission[1:] * beta[1:] / scale[1:, None]))
            loglik = float(np.log(scale).sum() + shift.sum())
            self.history_.append(loglik)
            self.start_ = gamma[0]
            self.trans_ = xi / xi.sum(1, keepdims=True)
            weight = gamma.sum(0)[:, None]
            self.means_ = gamma.T @ z / weight
            self.vars_ = np.maximum(gamma.T @ z**2 / weight - self.means_**2, self.var_floor)
            if loglik - previous < self.tol:
                break
            previous = loglik
        return self

    def filter(self, x):
        """P(state at t | observations up to t)."""
        z = (self._as_2d(x) - self.center_) / self.scale_
        return self._forward(self._emission(z)[0])[0]

    def state_means(self):
        return self.means_ * self.scale_ + self.center_

    @staticmethod
    def _as_2d(x):
        x = np.asarray(x, dtype=float)
        x = x[:, None] if x.ndim == 1 else x
        if not np.isfinite(x).all():
            raise ValueError("observations must be finite")
        return x

    def _emission(self, z):
        logp = -0.5 * (np.log(2 * np.pi * self.vars_) +
                       (z[:, None, :] - self.means_) ** 2 / self.vars_).sum(2)
        shift = logp.max(1)
        return np.exp(logp - shift[:, None]), shift

    def _forward(self, emission):
        alpha = np.empty_like(emission)
        scale = np.empty(len(emission))
        prior = self.start_
        for t, e in enumerate(emission):
            joint = prior * e
            scale[t] = joint.sum()
            alpha[t] = joint / scale[t]
            prior = alpha[t] @ self.trans_
        return alpha, scale
