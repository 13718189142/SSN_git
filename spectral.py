"""Spectral weights, objective, and natural residual evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .losses import BaseLoss
from .projection import ProjectionResult, min_sorted_gap, normalize_spectrum, project_permutahedron


Array = np.ndarray


def uniform_weights(n: int) -> Array:
    return np.ones(n, dtype=float) / n


def max_loss_weights(n: int) -> Array:
    w = np.zeros(n, dtype=float)
    w[0] = 1.0
    return w


def topk_weights(n: int, frac: float) -> Array:
    k = max(1, int(math.ceil(frac * n)))
    w = np.zeros(n, dtype=float)
    w[:k] = 1.0 / k
    return w


def cvar_weights(n: int, alpha: float) -> Array:
    return topk_weights(n, max(1.0 - alpha, 1.0 / n))


def exp_decay_weights(n: int, beta: float) -> Array:
    grid = np.linspace(0.0, 1.0, n)
    w = np.exp(-beta * grid)
    return normalize_spectrum(w)


def piecewise_weights(n: int) -> Array:
    cuts = [max(1, int(math.ceil(0.05 * n))), max(2, int(math.ceil(0.20 * n)))]
    w = np.empty(n, dtype=float)
    w[: cuts[0]] = 5.0
    w[cuts[0] : cuts[1]] = 2.0
    w[cuts[1] :] = 0.25
    return normalize_spectrum(w)


def make_spectrum(name: str, n: int, value: float | None = None) -> Array:
    key = name.lower()
    if key in {"uniform", "erm"}:
        return uniform_weights(n)
    if key in {"max", "max_loss"}:
        return max_loss_weights(n)
    if key in {"topk", "top_k"}:
        return topk_weights(n, 0.1 if value is None else float(value))
    if key == "cvar":
        return cvar_weights(n, 0.95 if value is None else float(value))
    if key in {"exp", "exp_decay", "smooth"}:
        return exp_decay_weights(n, 5.0 if value is None else float(value))
    if key == "piecewise":
        return piecewise_weights(n)
    raise ValueError(f"unknown spectrum: {name}")


@dataclass
class SpectralProblem:
    problem_id: str
    loss: BaseLoss
    sigma: Array
    seed: int
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sigma = normalize_spectrum(self.sigma)
        if self.loss.n != self.sigma.size:
            raise ValueError("loss and sigma dimensions are incompatible")

    @property
    def n(self) -> int:
        return self.loss.n

    @property
    def d(self) -> int:
        return self.loss.d

    def project_lambda(self, y: Array) -> ProjectionResult:
        return project_permutahedron(y, self.sigma)

    def losses(self, w: Array) -> Array:
        return self.loss.losses(w)

    def objective(self, w: Array) -> float:
        losses_desc = np.sort(self.losses(w))[::-1]
        return float(self.sigma @ losses_desc + self.loss.ridge_value(w))

    def residual_parts(self, w: Array, lam: Array) -> tuple[Array, Array, ProjectionResult]:
        losses = self.losses(w)
        r1 = self.loss.weighted_grad(w, lam)
        proj = self.project_lambda(lam + losses)
        r2 = lam - proj.value
        return r1, r2, proj

    def residual(self, w: Array, lam: Array) -> Array:
        r1, r2, _ = self.residual_parts(w, lam)
        return np.concatenate([r1, r2])

    def residual_norm(self, w: Array, lam: Array) -> float:
        r1, r2, _ = self.residual_parts(w, lam)
        return float(np.linalg.norm(r1) + np.linalg.norm(r2))

    def restored_lambda(self, w: Array, lam_raw: Array) -> ProjectionResult:
        return self.project_lambda(lam_raw + self.losses(w))

    def operator(self, w: Array, lam: Array) -> tuple[Array, Array]:
        return self.loss.weighted_grad(w, lam), -self.losses(w)

    def geometry(self, w: Array, lam: Array) -> dict[str, float | int]:
        u = lam + self.losses(w)
        proj = self.project_lambda(u)
        return {
            "num_active_blocks": proj.num_active_blocks,
            "min_sorted_u_gap": min_sorted_gap(u),
        }
