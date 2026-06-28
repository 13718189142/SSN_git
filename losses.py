"""Smooth finite-sample loss families used by the spectral-risk experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, log_expit


Array = np.ndarray


@dataclass
class BaseLoss:
    A: Array
    reg: float = 1e-6

    @property
    def n(self) -> int:
        return int(self.A.shape[0])

    @property
    def d(self) -> int:
        return int(self.A.shape[1])

    def base_losses(self, w: Array) -> Array:  # pragma: no cover - abstract
        raise NotImplementedError

    def base_grad_matrix(self, w: Array) -> Array:  # pragma: no cover - abstract
        raise NotImplementedError

    def base_hessian_weighted_matvec(self, w: Array, lam: Array, v: Array) -> Array:  # pragma: no cover - abstract
        raise NotImplementedError

    def ridge_value(self, w: Array) -> float:
        w = np.asarray(w, dtype=float)
        return 0.5 * float(self.reg) * float(w @ w)

    def ridge_grad(self, w: Array) -> Array:
        return float(self.reg) * np.asarray(w, dtype=float)

    def ridge_hessian_matvec(self, v: Array) -> Array:
        return float(self.reg) * np.asarray(v, dtype=float)

    def losses(self, w: Array) -> Array:
        """Return the unregularized sample losses used by the spectral term."""
        return self.base_losses(w)

    def regularized_losses(self, w: Array) -> Array:
        """Compatibility helper for the old split-ridge convention."""
        return self.base_losses(w) + self.ridge_value(w)

    def grad_matrix(self, w: Array) -> Array:
        """Rows are gradients of the unregularized sample losses."""
        return self.base_grad_matrix(w)

    def weighted_grad(self, w: Array, lam: Array) -> Array:
        return self.base_grad_matrix(w).T @ lam + self.ridge_grad(w)

    def hessian_weighted_matvec(self, w: Array, lam: Array, v: Array) -> Array:
        return self.base_hessian_weighted_matvec(w, lam, v) + self.ridge_hessian_matvec(v)

    def hessian_weighted_dense(self, w: Array, lam: Array) -> Array:
        eye = np.eye(self.d)
        return np.column_stack([self.hessian_weighted_matvec(w, lam, eye[:, j]) for j in range(self.d)])


@dataclass
class SquaredLoss(BaseLoss):
    b: Array | None = None

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, dtype=float)
        if self.b is None:
            raise ValueError("SquaredLoss requires b")
        self.b = np.asarray(self.b, dtype=float).reshape(-1)
        if self.A.shape[0] != self.b.size:
            raise ValueError("A and b have incompatible dimensions")

    def base_losses(self, w: Array) -> Array:
        w = np.asarray(w, dtype=float)
        residual = self.A @ w - self.b
        return 0.5 * residual**2

    def base_grad_matrix(self, w: Array) -> Array:
        w = np.asarray(w, dtype=float)
        residual = self.A @ w - self.b
        return residual[:, None] * self.A

    def base_hessian_weighted_matvec(self, w: Array, lam: Array, v: Array) -> Array:
        _ = w
        Av = self.A @ v
        return self.A.T @ (lam * Av)


@dataclass
class LogisticLoss(BaseLoss):
    y: Array | None = None

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, dtype=float)
        if self.y is None:
            raise ValueError("LogisticLoss requires labels y")
        self.y = np.asarray(self.y, dtype=float).reshape(-1)
        if self.A.shape[0] != self.y.size:
            raise ValueError("A and y have incompatible dimensions")
        self.y = np.where(self.y >= 0, 1.0, -1.0)

    def base_losses(self, w: Array) -> Array:
        w = np.asarray(w, dtype=float)
        yz = self.y * (self.A @ w)
        return -log_expit(yz)

    def base_grad_matrix(self, w: Array) -> Array:
        w = np.asarray(w, dtype=float)
        yz = self.y * (self.A @ w)
        coeff = -self.y * expit(-yz)
        return coeff[:, None] * self.A

    def base_hessian_weighted_matvec(self, w: Array, lam: Array, v: Array) -> Array:
        yz = self.y * (self.A @ w)
        p = expit(yz)
        weights = p * (1.0 - p)
        Av = self.A @ v
        return self.A.T @ (lam * weights * Av)


def _conditioned_matrix(n: int, d: int, kappa: float, rng: np.random.Generator) -> Array:
    raw_u = rng.normal(size=(n, d))
    u, _ = np.linalg.qr(raw_u, mode="reduced")
    raw_v = rng.normal(size=(d, d))
    v, _ = np.linalg.qr(raw_v)
    if d == 1:
        singulars = np.array([1.0])
    else:
        singulars = np.geomspace(1.0, 1.0 / max(float(kappa), 1.0), d)
    return np.sqrt(n) * (u * singulars) @ v.T


def _standardize_columns(A: Array) -> Array:
    A = A.copy()
    A -= A.mean(axis=0, keepdims=True)
    scale = A.std(axis=0, keepdims=True)
    scale[scale < 1e-12] = 1.0
    return A / scale


def apply_tie_pattern(A: Array, response: Array, tau_tie: float, rng: np.random.Generator, fraction: float = 0.18) -> tuple[Array, Array]:
    """Create duplicated or near-duplicated samples to stress projector cells."""
    if tau_tie < 0:
        raise ValueError("tau_tie must be nonnegative")
    A2 = A.copy()
    r2 = response.copy()
    n = A.shape[0]
    pairs = max(1, int(fraction * n) // 2)
    for j in range(pairs):
        src = j
        dst = n - 1 - j
        noise_scale = tau_tie
        A2[dst] = A2[src] + noise_scale * rng.normal(size=A.shape[1])
        r2[dst] = r2[src] + noise_scale * rng.normal()
    return A2, r2


def make_squared_loss(
    n: int,
    d: int,
    seed: int,
    *,
    kappa: float = 10.0,
    outlier_frac: float = 0.0,
    tau_tie: float = 1e-6,
    reg: float = 1e-6,
) -> tuple[SquaredLoss, Array]:
    rng = np.random.default_rng(seed)
    A = _standardize_columns(_conditioned_matrix(n, d, kappa, rng))
    w_true = rng.normal(size=d)
    b = A @ w_true + 0.05 * rng.normal(size=n)
    if outlier_frac > 0:
        m = int(round(outlier_frac * n))
        if m > 0:
            idx = rng.choice(n, size=m, replace=False)
            b[idx] += 8.0 * rng.normal(size=m)
    A, b = apply_tie_pattern(A, b, tau_tie, rng)
    return SquaredLoss(A=A, b=b, reg=reg), w_true


def make_logistic_loss(
    n: int,
    d: int,
    seed: int,
    *,
    kappa: float = 10.0,
    flip_frac: float = 0.0,
    tau_tie: float = 1e-6,
    reg: float = 1e-6,
) -> tuple[LogisticLoss, Array]:
    rng = np.random.default_rng(seed)
    A = _standardize_columns(_conditioned_matrix(n, d, kappa, rng))
    w_true = rng.normal(size=d)
    scores = A @ w_true + 0.2 * rng.normal(size=n)
    y = np.where(scores >= 0, 1.0, -1.0)
    if flip_frac > 0:
        m = int(round(flip_frac * n))
        if m > 0:
            idx = rng.choice(n, size=m, replace=False)
            y[idx] *= -1.0
    A, y = apply_tie_pattern(A, y, tau_tie, rng)
    y = np.where(y >= 0, 1.0, -1.0)
    return LogisticLoss(A=A, y=y, reg=reg), w_true
