"""Algorithms and trace logging for restored-line-search SSN experiments."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterator
import csv
import hashlib
from itertools import combinations
import math
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from .projection import (
    ProjectionResult,
    active_prefix_cuts,
    apply_hs_jacobian,
    blocks_from_cuts,
    copy_projection_with_blocks,
    cuts_from_blocks,
    feasibility_violations,
    min_sorted_gap,
    multiplier_support_cuts,
)
from .spectral import SpectralProblem


Array = np.ndarray

ACCEPTED_EVENTS = {"SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK", "FAIL"}


@dataclass
class AlgorithmParams:
    rho_E: float = 0.5
    rho_N: float = 0.9
    c_pi: float = 1.0
    gamma: float = 0.5
    m_ls: int = 10
    eta_N: float = 1.0
    eta_ls: float = 1e-3
    eg_gamma_bar: float = 1.0
    eg_theta: float = 0.5
    eg_nu: float = 0.9
    use_adaptive_theta: bool = True
    theta0: float = 1.0
    theta_min: float = 1e-3
    theta_max: float = 1e3
    alpha1: float = 1e-4
    alpha2: float = 1e-2
    beta0: float = 0.5
    beta1: float = 2.0
    beta2: float = 10.0
    mu_scale: float = 1.0
    mu_min: float = 1e-16
    tol: float = 1e-12
    secondary_tol: float = 1e-12
    max_outer: int = 80
    # Use max_inner <= 0 or None to remove the fixed EG inner-iteration cap.
    # Time, nonfinite, and stagnation guards still apply.
    max_inner: int | None = 2000
    eg_target_rtol: float = 1e-12
    eg_target_atol: float = 1e-14
    eg_stagnation_window: int = 200
    eg_stagnation_rtol: float = 1e-10
    eg_stagnation_atol: float = 1e-16
    cg_rtol: float = 1e-9
    cg_atol: float = 1e-12
    cg_maxiter: int | None = None
    # Numerical floor for the SSN linear forcing acceptance.  The theoretical
    # eta_N*r_k^2 ratio is still logged separately for paper diagnostics.
    forcing_abs_floor: float = 1e-12
    time_limit: float = 120.0
    compat_abs_tol: float = 1e-12
    projector_tol: float = 1e-10
    # Exact enumeration is exponential in the number of weakly active cuts.
    # If the number of free cuts is at most max_free_cuts_full_enum, all
    # candidates K with support(nu) subset K subset active_cuts are tried.
    # Otherwise, a prioritized budgeted schedule is used.
    max_free_cuts_full_enum: int = 16
    max_projector_candidates: int = 128
    objective_ref: float | None = None
    profile_limit_per_run: int = 4


@dataclass
class DirectionResult:
    dw: Array
    dlam: Array
    cg_iters: int
    cg_residual: float
    linear_residual_abs: float
    linear_forcing_bound: float
    linear_forcing_ratio: float
    linear_forcing_effective_bound: float
    linear_forcing_effective_ratio: float
    forcing_floor_active: bool
    hvp_calls: int
    projection: ProjectionResult
    mu: float
    spd_probe_min: float
    ok: bool = True
    message: str = ""
    candidate_piece: str = "current"


def clip_theta(theta: float, params: AlgorithmParams) -> float:
    return float(min(max(theta, params.theta_min), params.theta_max))


def initial_theta(params: AlgorithmParams) -> float:
    return clip_theta(params.theta0, params)


def update_theta(theta_k: float, rho_k: float, params: AlgorithmParams) -> tuple[float, str]:
    if not params.use_adaptive_theta:
        return theta_k, "THETA_UNCHANGED"
    if not math.isfinite(rho_k):
        return clip_theta(params.beta2 * theta_k, params), "THETA_FAILSAFE"
    if rho_k >= params.alpha2:
        theta_next = max(params.theta_min, params.beta0 * theta_k)
        theta_event = "THETA_DECREASE"
    elif rho_k >= params.alpha1:
        theta_next = min(params.theta_max, params.beta1 * theta_k)
        theta_event = "THETA_INCREASE_MILD"
    else:
        theta_next = min(params.theta_max, params.beta2 * theta_k)
        theta_event = "THETA_INCREASE_STRONG"
    return clip_theta(theta_next, params), theta_event


def regularization_mu(rk: float, theta_k: float, params: AlgorithmParams) -> float:
    if params.use_adaptive_theta:
        return float(max(theta_k * rk, params.mu_min))
    return float(max(params.mu_scale * rk, params.mu_min))


def eg_inner_limit(params: AlgorithmParams) -> int | None:
    if params.max_inner is None or params.max_inner <= 0:
        return None
    return int(params.max_inner)


def eg_target_reached(residual: float, target: float, params: AlgorithmParams) -> bool:
    if not math.isfinite(residual):
        return False
    slack = params.eg_target_atol + params.eg_target_rtol * max(abs(target), np.finfo(float).tiny)
    return residual <= target + slack


def compatibility_threshold(rk: float, params: AlgorithmParams) -> float:
    return float(params.c_pi * rk * rk + params.compat_abs_tol)


def _safe_log_gap(value: float) -> float:
    if not math.isfinite(value):
        return math.inf
    return max(value, 0.0)


def _write_csv_union(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _copy_projector_with_blocks(base: ProjectionResult, blocks: tuple[tuple[int, int], ...]) -> ProjectionResult:
    """Backward-compatible local wrapper."""
    return copy_projection_with_blocks(base, blocks)


def legacy_candidate_projectors(problem: SpectralProblem, w: Array, lam: Array) -> list[tuple[str, ProjectionResult]]:
    """Return the old three-point heuristic HS-Jacobian candidate set.

    This is kept only for diagnostics.  The main algorithm should use
    ``candidate_projectors`` below.
    """
    current = problem.project_lambda(lam + problem.losses(w))
    n = problem.n
    singleton_blocks = tuple((i, i + 1) for i in range(n))
    full_face_blocks = ((0, n),)
    return [
        ("current", current),
        ("vertex_like", _copy_projector_with_blocks(current, singleton_blocks)),
        ("full_face", _copy_projector_with_blocks(current, full_face_blocks)),
    ]


def _iter_powerset_by_size(items: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    """Yield subsets in increasing cardinality order."""
    items = tuple(items)
    for r in range(len(items) + 1):
        for comb in combinations(items, r):
            yield comb


def _candidate_name_from_cuts(cuts: tuple[int, ...], n: int, prefix: str = "K") -> str:
    if not cuts:
        return f"{prefix}_empty"
    if len(cuts) == n - 1:
        return f"{prefix}_all_{n - 1}"
    payload = ",".join(str(cut) for cut in cuts).encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=4).hexdigest()
    return f"{prefix}_{len(cuts)}cuts_{digest}"


def _projector_cut_sets(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    *,
    tol: float,
) -> tuple[ProjectionResult, set[int], set[int], set[int], tuple[int, ...]]:
    """Compute active/support/current/free cuts for u=lambda+loss(w).

    The implementation follows the fixed-sorting-branch convention used by
    ``project_permutahedron``.  In exact arithmetic,

        support_cuts subset active_cuts.

    Numerically, we first compute raw support from positive jumps of the stored
    multiplier variable and then force those support cuts to be active.  This
    avoids accidentally dropping mandatory cuts because of prefix-equality
    tolerance.
    """
    base = problem.project_lambda(lam + problem.losses(w))
    n = problem.n

    active_set = set(active_prefix_cuts(base, tol=tol))
    support_set = set(multiplier_support_cuts(base, active_cuts=None, tol=tol))

    # Numerical protection: theory gives support_set subset active_set.
    active_set |= support_set

    # Current PAVA affine cell.  This is a priority candidate, but it is not
    # used to define support.  Mandatory support cuts are always included.
    current_set = (set(cuts_from_blocks(base.blocks, n)) & active_set) | support_set
    free_cuts = tuple(sorted(active_set - support_set))
    return base, active_set, support_set, current_set, free_cuts


def iter_candidate_projectors(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    *,
    tol: float = 1e-10,
    max_free_cuts_full_enum: int = 16,
    max_projector_candidates: int = 128,
) -> Iterator[tuple[str, ProjectionResult]]:
    """Yield HS-Jacobian candidates without materializing the whole set.

    Fixed-sorting-branch exact candidates are indexed by

        support(nu) subset K subset active_cuts.

    Hence the exact number of candidates is

        2 ** len(active_cuts - support(nu)).

    If that number is safe, this generator enumerates all candidates.  If it is
    not safe, it uses a deterministic prioritized budget:

    1. K = support(nu);
    2. K = current PAVA affine-cell cuts;
    3. K = active_cuts;
    4. one-cut perturbations around support/current until the budget is reached.

    This prevents exponential blow-up on highly degenerate large instances.
    """
    base, active_set, support_set, current_set, free_cuts = _projector_cut_sets(
        problem, w, lam, tol=tol
    )
    n = problem.n
    max_projector_candidates = max(1, int(max_projector_candidates))
    max_free_cuts_full_enum = max(0, int(max_free_cuts_full_enum))

    seen_blocks: set[tuple[tuple[int, int], ...]] = set()
    emitted = 0

    def maybe_emit(cuts: set[int] | tuple[int, ...], prefix: str) -> tuple[str, ProjectionResult] | None:
        nonlocal emitted
        # Ensure mandatory support cuts are always present and illegal cuts are removed.
        legal_cuts = tuple(sorted((set(cuts) | support_set) & active_set))
        blocks = blocks_from_cuts(legal_cuts, n)
        if blocks in seen_blocks:
            return None
        seen_blocks.add(blocks)
        emitted += 1
        name = _candidate_name_from_cuts(legal_cuts, n, prefix=prefix)
        return name, _copy_projector_with_blocks(base, blocks)

    # Priority candidates.  These are cheap and often sufficient in practice.
    for cuts, prefix in (
        (support_set, "support"),
        (current_set, "current"),
        (active_set, "active"),
    ):
        item = maybe_emit(cuts, prefix)
        if item is not None:
            yield item
            if emitted >= max_projector_candidates:
                return

    # Exact enumeration when the free set is small.
    if len(free_cuts) <= max_free_cuts_full_enum:
        for extra in _iter_powerset_by_size(free_cuts):
            item = maybe_emit(support_set | set(extra), "full")
            if item is not None:
                yield item
                if emitted >= max_projector_candidates:
                    return
        return

    # Budgeted mode for highly degenerate large instances.
    for q in free_cuts:
        item = maybe_emit(support_set | {q}, "support_plus1")
        if item is not None:
            yield item
            if emitted >= max_projector_candidates:
                return

    current_free = current_set - support_set
    for q in free_cuts:
        trial = set(current_set)
        if q in current_free:
            trial.remove(q)
            prefix = "current_minus1"
        else:
            trial.add(q)
            prefix = "current_plus1"
        item = maybe_emit(trial, prefix)
        if item is not None:
            yield item
            if emitted >= max_projector_candidates:
                return


def all_candidate_projectors(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    *,
    tol: float = 1e-10,
    max_free_cuts_full_enum: int = 16,
    max_projector_candidates: int = 128,
) -> list[tuple[str, ProjectionResult]]:
    """Return a list of candidates using the same safe policy as the generator."""
    return list(
        iter_candidate_projectors(
            problem,
            w,
            lam,
            tol=tol,
            max_free_cuts_full_enum=max_free_cuts_full_enum,
            max_projector_candidates=max_projector_candidates,
        )
    )


def candidate_projectors(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    *,
    tol: float = 1e-10,
    max_free_cuts_full_enum: int = 16,
    max_projector_candidates: int = 128,
) -> Iterator[tuple[str, ProjectionResult]]:
    """Return the fixed-sorting-branch HS-Jacobian candidate stream."""
    yield from iter_candidate_projectors(
        problem,
        w,
        lam,
        tol=tol,
        max_free_cuts_full_enum=max_free_cuts_full_enum,
        max_projector_candidates=max_projector_candidates,
    )

def compute_direction(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    rk: float,
    params: AlgorithmParams,
    projector: ProjectionResult | None = None,
    candidate_piece: str = "current",
    theta_k: float | None = None,
) -> DirectionResult:
    """Compute the regularized reduced-Schur SSN direction by matrix-free CG."""
    r1, r2, current_proj = problem.residual_parts(w, lam)
    proj = projector if projector is not None else current_proj
    B = problem.loss.grad_matrix(w)  # rows are sample gradients
    d = problem.d
    theta = initial_theta(params) if theta_k is None else clip_theta(theta_k, params)
    mu = regularization_mu(rk, theta, params)
    hvp_calls = 0

    def p(v: Array) -> Array:
        return apply_hs_jacobian(v, proj)

    def cinv(v: Array) -> Array:
        pv = p(v)
        return (pv / mu) + ((v - pv) / (1.0 + mu))

    cinv_r2 = cinv(r2)
    rhs = r1 - B.T @ cinv_r2
    rhs_norm = float(np.linalg.norm(rhs))
    forcing_bound = float(params.eta_N * rk * rk)
    forcing_effective_bound = float(max(forcing_bound, params.forcing_abs_floor))
    forcing_floor_active = bool(forcing_effective_bound > forcing_bound)

    def matvec(v: Array) -> Array:
        nonlocal hvp_calls
        hvp_calls += 1
        b_v = B @ v
        return problem.loss.hessian_weighted_matvec(w, lam, v) + mu * v + (B.T @ p(b_v)) / mu

    operator = LinearOperator((d, d), matvec=matvec, dtype=float)
    cg_iters = 0

    def callback(_: Array) -> None:
        nonlocal cg_iters
        cg_iters += 1

    maxiter = params.cg_maxiter or max(20, 5 * d)
    # The theoretical inexact Newton condition is absolute:
    # ||(J_k + mu_k I)d_k + R(z_k)|| <= eta_N ||R(z_k)||^2.
    # In double precision this can become far below attainable accuracy near
    # the 1e-12 target, so the algorithm uses the effective numerical bound
    # max(eta_N*r_k^2, forcing_abs_floor) while preserving the theory ratio as
    # a diagnostic column.
    cg_atol = min(params.cg_atol, forcing_effective_bound)
    cg_rtol = min(params.cg_rtol, forcing_effective_bound / max(rhs_norm, 1e-300))
    try:
        dw, info = cg(operator, rhs, rtol=cg_rtol, atol=cg_atol, maxiter=maxiter, callback=callback)
    except TypeError:
        dw, info = cg(operator, rhs, tol=cg_rtol, maxiter=maxiter, callback=callback)
    if info < 0:
        return DirectionResult(
            dw=np.zeros(d),
            dlam=np.zeros(problem.n),
            cg_iters=cg_iters,
            cg_residual=math.inf,
            linear_residual_abs=math.inf,
            linear_forcing_bound=forcing_bound,
            linear_forcing_ratio=math.inf,
            linear_forcing_effective_bound=forcing_effective_bound,
            linear_forcing_effective_ratio=math.inf,
            forcing_floor_active=forcing_floor_active,
            hvp_calls=hvp_calls,
            projection=proj,
            mu=mu,
            spd_probe_min=math.nan,
            ok=False,
            message=f"cg breakdown info={info}",
            candidate_piece=candidate_piece,
        )
    dlam = cinv(r2 + p(B @ dw))
    residual_w = matvec(dw) - rhs
    pb_dw = p(B @ dw)
    residual_lam = -pb_dw + (dlam - p(dlam)) + mu * dlam - r2
    linear_residual_abs = float(np.linalg.norm(np.concatenate([residual_w, residual_lam])))
    linear_forcing_ratio = linear_residual_abs / max(forcing_bound, 1e-300)
    linear_forcing_effective_ratio = linear_residual_abs / max(forcing_effective_bound, 1e-300)
    cg_residual = float(np.linalg.norm(residual_w) / max(1.0, rhs_norm))
    forcing_ok = linear_residual_abs <= forcing_effective_bound

    rng = np.random.default_rng(12345)
    probes = []
    for _ in range(6):
        v = rng.normal(size=d)
        probes.append(float(v @ matvec(v)) / max(float(v @ v), 1e-30))
    return DirectionResult(
        dw=dw,
        dlam=dlam,
        cg_iters=cg_iters,
        cg_residual=cg_residual,
        linear_residual_abs=linear_residual_abs,
        linear_forcing_bound=forcing_bound,
        linear_forcing_ratio=linear_forcing_ratio,
        linear_forcing_effective_bound=forcing_effective_bound,
        linear_forcing_effective_ratio=linear_forcing_effective_ratio,
        forcing_floor_active=forcing_floor_active,
        hvp_calls=hvp_calls,
        projection=proj,
        mu=mu,
        spd_probe_min=float(min(probes)),
        ok=forcing_ok,
        message=(
            ""
            if forcing_ok
            else (
                f"linear residual {linear_residual_abs:.3e} > "
                f"effective forcing bound {forcing_effective_bound:.3e} "
                f"(eta_N*r^2 {forcing_bound:.3e})"
            )
        ),
        candidate_piece=candidate_piece,
    )


def _trial(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    direction: DirectionResult,
    rk: float,
    alpha: float,
    params: AlgorithmParams,
    *,
    restore: bool,
) -> dict[str, object]:
    losses = problem.losses(w)
    u = lam + losses
    w_raw = w - alpha * direction.dw
    lam_raw = lam - alpha * direction.dlam
    u_trial = lam_raw + problem.losses(w_raw)
    proj_trial = problem.project_lambda(u_trial)
    if restore:
        lam_trial = proj_trial.value
    else:
        lam_trial = lam_raw
    residual_trial = problem.residual_norm(w_raw, lam_trial)
    delta_pi = proj_trial.value - direction.projection.value - apply_hs_jacobian(u_trial - u, direction.projection)
    compat_norm = float(np.linalg.norm(delta_pi))
    compat_ratio = compat_norm / max(rk * rk, 1e-300)
    threshold = compatibility_threshold(rk, params)
    compat_effective_ratio = compat_norm / max(threshold, np.finfo(float).tiny)
    return {
        "w": w_raw,
        "lam": lam_trial,
        "lam_raw": lam_raw,
        "residual_norm": residual_trial,
        "residual_ratio": residual_trial / max(rk, 1e-300),
        "compat_norm": compat_norm,
        "compat_ratio": compat_ratio,
        "compat_threshold": threshold,
        "compat_effective_ratio": compat_effective_ratio,
        "alpha": alpha,
        "projection_calls": 1,
        "num_active_blocks": proj_trial.num_active_blocks,
        "min_sorted_u_gap": min_sorted_gap(u_trial),
    }


def _reason(compat_pass: bool, residual_pass: bool) -> str:
    if compat_pass and residual_pass:
        return "none"
    if not compat_pass and not residual_pass:
        return "both"
    if not compat_pass:
        return "compatibility"
    return "residual"


def direction_quality_rho(problem: SpectralProblem, w: Array, lam: Array, direction: DirectionResult) -> float:
    """Compute rho_k from the raw full trial and the stored correction.

    The code stores a correction c_k and applies z_{k}^{N}=z_k-c_k.  With the
    additive-step convention d_k=-c_k, this is the sign-adjusted quantity
    -<R(z_k+d_k), d_k>/||d_k||^2, which is positive for a good regularized
    Newton correction.
    """
    d_norm_sq = float(np.dot(direction.dw, direction.dw) + np.dot(direction.dlam, direction.dlam))
    if d_norm_sq <= 1e-300:
        return -math.inf
    w_raw = w - direction.dw
    lam_raw = lam - direction.dlam
    residual_raw = problem.residual(w_raw, lam_raw)
    correction = np.concatenate([direction.dw, direction.dlam])
    return float(np.dot(residual_raw, correction) / d_norm_sq)


def _base_row(
    problem: SpectralProblem,
    method: str,
    k: int,
    event_type: str,
    residual_norm: float,
    objective: float,
    time_sec: float,
    cumulative: float,
    params: AlgorithmParams,
) -> dict[str, object]:
    ref = params.objective_ref
    gap = math.nan if ref is None else _safe_log_gap(objective - ref)
    meta = {
        "problem_id": problem.problem_id,
        "seed": problem.seed,
        "method": method,
        "k": k,
        "time_sec": time_sec,
        "cum_time_sec": cumulative,
        "residual_norm": residual_norm,
        "objective": objective,
        "objective_gap": gap,
        "event_type": event_type,
        "target_residual": params.tol,
        "stage": problem.metadata.get("stage", ""),
        "loss_type": problem.metadata.get("loss_type", ""),
        "spectrum": problem.metadata.get("spectrum", ""),
        "n": problem.n,
        "d": problem.d,
        "kappa": problem.metadata.get("kappa", ""),
        "tau_tie": problem.metadata.get("tau_tie", ""),
        "outlier_or_flip": problem.metadata.get("outlier_or_flip", ""),
    }
    return meta


def _empty_step_fields(params: AlgorithmParams, theta_k: float | str = "", theta_next: float | str = "") -> dict[str, object]:
    return {
        "line_search_j": "",
        "alpha": "",
        "full_trial_accepted": "",
        "reject_reason_full": "",
        "compat_norm": "",
        "compat_ratio": "",
        "compat_threshold": "",
        "compat_effective_ratio": "",
        "residual_ratio_trial": "",
        "eg_inner_iters": 0,
        "eg_backtracks": 0,
        "eg_fallback_status": "",
        "eg_target_residual": "",
        "eg_final_ratio": "",
        "eg_target_met": "",
        "cg_iters": 0,
        "cg_residual": "",
        "linear_residual_abs": "",
        "linear_forcing_bound": "",
        "linear_forcing_ratio": "",
        "linear_forcing_effective_bound": "",
        "linear_forcing_effective_ratio": "",
        "forcing_floor_active": "",
        "hvp_calls": 0,
        "projection_calls": 0,
        "num_active_blocks": "",
        "min_sorted_u_gap": "",
        "step_norm_w": "",
        "step_norm_lambda": "",
        "termination_reason": "",
        "spd_probe_min": "",
        "candidate_piece": "",
        "theta_k": theta_k,
        "mu_k": "",
        "rho_k": "",
        "theta_next": theta_next,
        "theta_event": "THETA_UNCHANGED",
        "use_adaptive_theta": params.use_adaptive_theta,
    }


def _initial_row(problem: SpectralProblem, method: str, w: Array, lam: Array, params: AlgorithmParams) -> dict[str, object]:
    r = problem.residual_norm(w, lam)
    row = _base_row(problem, method, -1, "INIT", r, problem.objective(w), 0.0, 0.0, params)
    row.update(
        {
            "line_search_j": "",
            "alpha": "",
            "full_trial_accepted": "",
            "reject_reason_full": "",
            "compat_norm": "",
            "compat_ratio": "",
            "compat_threshold": "",
            "compat_effective_ratio": "",
            "residual_ratio_trial": "",
            "eg_inner_iters": 0,
            "eg_backtracks": 0,
            "eg_fallback_status": "",
            "eg_target_residual": "",
            "eg_final_ratio": "",
            "eg_target_met": "",
            "cg_iters": 0,
            "cg_residual": "",
            "linear_residual_abs": "",
            "linear_forcing_bound": "",
            "linear_forcing_ratio": "",
            "linear_forcing_effective_bound": "",
            "linear_forcing_effective_ratio": "",
            "forcing_floor_active": "",
            "hvp_calls": 0,
            "projection_calls": 1,
            "num_active_blocks": problem.geometry(w, lam)["num_active_blocks"],
            "min_sorted_u_gap": problem.geometry(w, lam)["min_sorted_u_gap"],
            "step_norm_w": 0.0,
            "step_norm_lambda": 0.0,
            "termination_reason": "",
            "spd_probe_min": "",
            "candidate_piece": "",
            "theta_k": initial_theta(params),
            "mu_k": "",
            "rho_k": "",
            "theta_next": initial_theta(params),
            "theta_event": "THETA_UNCHANGED",
            "use_adaptive_theta": params.use_adaptive_theta,
        }
    )
    return row


def _eg_project(problem: SpectralProblem, w: Array, lam: Array) -> tuple[Array, Array, int]:
    proj = problem.project_lambda(lam)
    return w, proj.value, 1


def eg_fallback(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    rk: float,
    params: AlgorithmParams,
    deadline: float | None = None,
) -> tuple[Array, Array, dict[str, int | float | str | bool]]:
    """Run EG until the macro residual target is reached or a guard stops it."""
    target = params.rho_E * rk
    # EG fallback starts from y^0 = z_k in Omega.  If numerical drift makes the
    # multiplier infeasible, project lambda itself onto the permutahedron; do
    # not apply the SSN restoration map Pi(lambda + ell(w)) here.
    lam_cur = problem.project_lambda(lam).value
    w_cur = w.copy()
    gamma = params.eg_gamma_bar
    projection_calls = 1
    backtracks = 0
    inner = 0
    status = "EG_FALLBACK_MAX_INNER"
    r_cur = problem.residual_norm(w_cur, lam_cur)
    best_recent = r_cur
    stagnation_window = max(int(params.eg_stagnation_window), 1)
    max_inner = eg_inner_limit(params)

    if eg_target_reached(r_cur, target, params):
        status = "EG_FALLBACK_SUCCESS"
    while status == "EG_FALLBACK_MAX_INNER":
        if max_inner is not None and inner >= max_inner:
            break
        if deadline is not None and perf_counter() >= deadline:
            status = "EG_FALLBACK_TIME_LIMIT"
            break
        inner += 1
        fw, flam = problem.operator(w_cur, lam_cur)
        if not np.all(np.isfinite(fw)) or not np.all(np.isfinite(flam)):
            status = "EG_FALLBACK_NONFINITE"
            break
        f_vec = np.concatenate([fw, flam])
        accepted = False
        local_gamma = gamma
        last = None
        for _ in range(80):
            w_bar = w_cur - local_gamma * fw
            lam_bar = problem.project_lambda(lam_cur - local_gamma * flam).value
            projection_calls += 1
            fw_bar, flam_bar = problem.operator(w_bar, lam_bar)
            if (
                not np.all(np.isfinite(w_bar))
                or not np.all(np.isfinite(lam_bar))
                or not np.all(np.isfinite(fw_bar))
                or not np.all(np.isfinite(flam_bar))
            ):
                local_gamma *= params.eg_theta
                backtracks += 1
                continue
            y_diff = np.concatenate([w_cur - w_bar, lam_cur - lam_bar])
            f_diff = f_vec - np.concatenate([fw_bar, flam_bar])
            lhs = local_gamma * np.linalg.norm(f_diff)
            rhs = params.eg_nu * np.linalg.norm(y_diff)
            last = (w_bar, lam_bar, fw_bar, flam_bar)
            if lhs <= rhs + 1e-14 or local_gamma <= 1e-14:
                accepted = True
                break
            local_gamma *= params.eg_theta
            backtracks += 1
        if not accepted and last is None:
            status = "EG_FALLBACK_LINESEARCH_FAIL"
            break
        assert last is not None
        w_bar, lam_bar, fw_bar, flam_bar = last
        w_next = w_cur - local_gamma * fw_bar
        lam_next = problem.project_lambda(lam_cur - local_gamma * flam_bar).value
        projection_calls += 1
        w_cur, lam_cur = w_next, lam_next
        gamma = local_gamma
        r_cur = problem.residual_norm(w_cur, lam_cur)
        if not math.isfinite(r_cur):
            status = "EG_FALLBACK_NONFINITE"
            break
        if eg_target_reached(r_cur, target, params):
            status = "EG_FALLBACK_SUCCESS"
            break
        if inner % stagnation_window == 0:
            improvement = best_recent - r_cur
            required = params.eg_stagnation_atol + params.eg_stagnation_rtol * max(best_recent, np.finfo(float).tiny)
            if improvement <= required:
                status = "EG_FALLBACK_NUMERICAL_STAGNATION"
                break
            best_recent = min(best_recent, r_cur)
    if max_inner is not None and inner >= max_inner and status == "EG_FALLBACK_MAX_INNER":
        status = "EG_FALLBACK_MAX_INNER"
    elif max_inner is None and status == "EG_FALLBACK_MAX_INNER":
        # With no fixed inner cap, this state means the loop ended before a
        # status-specific guard could be assigned.  Keep it explicit.
        status = "EG_FALLBACK_INTERRUPTED"
    target_met = eg_target_reached(r_cur, target, params)
    if target_met:
        status = "EG_FALLBACK_SUCCESS"
    elif deadline is not None and perf_counter() >= deadline and status == "EG_FALLBACK_MAX_INNER":
        status = "EG_FALLBACK_TIME_LIMIT"
    return (
        w_cur,
        lam_cur,
        {
            "eg_inner_iters": inner,
            "eg_backtracks": backtracks,
            "projection_calls": projection_calls,
            "gamma": gamma,
            "eg_fallback_status": status,
            "eg_target_residual": target,
            "eg_final_ratio": r_cur / max(rk, 1e-300),
            "eg_target_met": target_met,
        },
    )


def run_method(
    problem: SpectralProblem,
    method: str,
    params: AlgorithmParams,
    output_dir: Path | None = None,
) -> list[dict[str, object]]:
    """Run one method and return a list of trace rows."""
    w = np.zeros(problem.d, dtype=float)
    # Pseudocode line 1: restore the initial multiplier if necessary.
    lam = problem.restored_lambda(w, problem.sigma.copy()).value
    rows = [_initial_row(problem, method, w, lam, params)]
    cumulative = 0.0
    initial_residual = rows[0]["residual_norm"]
    # Match the paper-facing reports: terminate only at an absolute residual
    # target, not a looser relative tolerance.
    tol = params.tol
    deadline = perf_counter() + params.time_limit if params.time_limit and params.time_limit > 0 else None
    profiles_written = 0
    theta_k = initial_theta(params)

    if method == "eg_only":
        max_outer = max(params.max_outer, 1)
    else:
        max_outer = params.max_outer

    stopped = False
    for k in range(max_outer):
        rk = problem.residual_norm(w, lam)
        if rk <= tol:
            row = _base_row(problem, method, k, "STOP", rk, problem.objective(w), 0.0, cumulative, params)
            row.update(_empty_step_fields(params, theta_k=theta_k, theta_next=theta_k))
            row["termination_reason"] = "residual_tolerance"
            rows.append(row)
            stopped = True
            break
        if deadline is not None and perf_counter() >= deadline:
            row = _base_row(problem, method, k, "FAIL", rk, problem.objective(w), 0.0, cumulative, params)
            row.update(_empty_step_fields(params, theta_k=theta_k, theta_next=theta_k))
            row["termination_reason"] = "time_limit"
            rows.append(row)
            stopped = True
            break

        start = perf_counter()
        previous_w = w.copy()
        previous_lam = lam.copy()
        theta_current = theta_k
        projection_calls = 0
        event = "FAIL"
        line_j: int | str = ""
        alpha: float | str = ""
        full_accepted = False
        reject_reason = ""
        compat_norm: float | str = ""
        compat_ratio: float | str = ""
        compat_threshold_value: float | str = ""
        compat_effective_ratio: float | str = ""
        residual_ratio: float | str = ""
        eg_stats: dict[str, int | float | str | bool] = {
            "eg_inner_iters": 0,
            "eg_backtracks": 0,
            "projection_calls": 0,
            "eg_fallback_status": "",
            "eg_target_residual": "",
            "eg_final_ratio": "",
            "eg_target_met": "",
        }
        cg_iters = 0
        cg_residual: float | str = ""
        linear_residual_abs: float | str = ""
        linear_forcing_bound: float | str = ""
        linear_forcing_ratio: float | str = ""
        linear_forcing_effective_bound: float | str = ""
        linear_forcing_effective_ratio: float | str = ""
        forcing_floor_active: bool | str = ""
        hvp_calls = 0
        spd_probe_min: float | str = ""
        trial_for_row: dict[str, object] | None = None
        candidate_piece = ""
        mu_k: float | str = ""
        rho_k: float | str = ""
        theta_next: float | str = theta_current
        theta_event = "THETA_UNCHANGED"

        if method == "eg_only":
            w, lam, eg_stats = eg_fallback(problem, w, lam, rk, params, deadline)
            event = "EG_FALLBACK"
            projection_calls += int(eg_stats["projection_calls"])
        else:
            accepted_candidate = False
            theta_updated = False
            invalid_direction_seen = False
            projection_calls += 1  # candidate set construction uses one projector evaluation.
            for candidate_name, projector in candidate_projectors(
                problem,
                w,
                lam,
                tol=params.projector_tol,
                max_free_cuts_full_enum=params.max_free_cuts_full_enum,
                max_projector_candidates=params.max_projector_candidates,
            ):
                direction = compute_direction(problem, w, lam, rk, params, projector, candidate_name, theta_k=theta_current)
                projection_calls += 1
                candidate_piece = candidate_name
                mu_k = direction.mu
                cg_iters = direction.cg_iters
                cg_residual = direction.cg_residual
                linear_residual_abs = direction.linear_residual_abs
                linear_forcing_bound = direction.linear_forcing_bound
                linear_forcing_ratio = direction.linear_forcing_ratio
                linear_forcing_effective_bound = direction.linear_forcing_effective_bound
                linear_forcing_effective_ratio = direction.linear_forcing_effective_ratio
                forcing_floor_active = direction.forcing_floor_active
                hvp_calls = direction.hvp_calls
                spd_probe_min = direction.spd_probe_min
                if not direction.ok or not np.all(np.isfinite(direction.dw)) or not np.all(np.isfinite(direction.dlam)):
                    reject_reason = direction.message or "linear_solve"
                    invalid_direction_seen = True
                    continue
                if not theta_updated:
                    rho_k = direction_quality_rho(problem, w, lam, direction)
                    theta_next, theta_event = update_theta(theta_current, float(rho_k), params)
                    theta_updated = True

                full_trial = _trial(
                    problem,
                    w,
                    lam,
                    direction,
                    rk,
                    1.0,
                    params,
                    restore=(method != "hybrid_no_restoration"),
                )
                projection_calls += int(full_trial["projection_calls"])
                compat_pass = True
                if method not in {"hybrid_line_residual_only", "hybrid_no_restoration"}:
                    compat_pass = float(full_trial["compat_effective_ratio"]) <= 1.0
                if method == "hybrid_line_armijo":
                    residual_pass = float(full_trial["residual_norm"]) <= (1.0 - params.eta_ls) * rk
                else:
                    residual_pass = float(full_trial["residual_norm"]) <= params.rho_N * rk
                full_accepted = bool(compat_pass and residual_pass)
                reject_reason = _reason(compat_pass, residual_pass)

                if method == "hybrid_no_restoration":
                    lam_feas = feasibility_violations(np.asarray(full_trial["lam"]), problem.sigma)["max"]
                    if direction.spd_probe_min <= 1e-12 or lam_feas > 1e-6:
                        full_accepted = False
                        reject_reason = "spd_or_feasibility"

                if full_accepted and method == "hybrid_full":
                    event = "SSN_FULL"
                    line_j = 0
                    alpha = 1.0
                    trial_for_row = full_trial
                    w = np.asarray(full_trial["w"])
                    lam = np.asarray(full_trial["lam"])
                    accepted_candidate = True
                    break
                elif full_accepted and method in {"hybrid_line_fixed", "hybrid_line_armijo", "hybrid_line_residual_only", "hybrid_no_restoration"}:
                    event = "LS_FIRST" if method != "hybrid_no_restoration" else "SSN_FULL"
                    line_j = 0
                    alpha = 1.0
                    trial_for_row = full_trial
                    w = np.asarray(full_trial["w"])
                    lam = np.asarray(full_trial["lam"])
                    accepted_candidate = True
                    break
                elif method in {"hybrid_line_fixed", "hybrid_line_armijo", "hybrid_line_residual_only"}:
                    accepted = False
                    profile_rows: list[dict[str, object]] = []
                    seen_profile_alphas: set[float] = set()
                    accepted_alpha: float | None = None

                    def append_profile_row(a: float, line_index: int | str, trial: dict[str, object], *, actual_trial: bool) -> None:
                        trial_compat_pass = True
                        if method != "hybrid_line_residual_only":
                            trial_compat_pass = float(trial["compat_effective_ratio"]) <= 1.0
                        if method == "hybrid_line_armijo":
                            trial_residual_pass = float(trial["residual_norm"]) <= (1.0 - params.eta_ls * a) * rk
                        else:
                            trial_residual_pass = float(trial["residual_norm"]) <= params.rho_N * rk
                        profile_rows.append(
                            {
                                "problem_id": problem.problem_id,
                                "seed": problem.seed,
                                "method": method,
                                "k": k,
                                "candidate_piece": candidate_name,
                                "alpha": a,
                                "line_search_j": line_index,
                                "actual_trial": actual_trial,
                                "residual_ratio": trial["residual_ratio"],
                                "compat_ratio": trial["compat_ratio"],
                                "compat_threshold": trial["compat_threshold"],
                                "compat_effective_ratio": trial["compat_effective_ratio"],
                                "compat_pass": trial_compat_pass,
                                "residual_pass": trial_residual_pass,
                                "accepted": False,
                            }
                        )
                        seen_profile_alphas.add(round(float(a), 15))

                    for j in range(0, params.m_ls + 1):
                        a = params.gamma**j
                        trial = _trial(problem, w, lam, direction, rk, a, params, restore=True)
                        projection_calls += int(trial["projection_calls"])
                        append_profile_row(a, j, trial, actual_trial=True)
                        trial_compat_pass = bool(profile_rows[-1]["compat_pass"])
                        trial_residual_pass = bool(profile_rows[-1]["residual_pass"])
                        if trial_compat_pass and trial_residual_pass:
                            accepted = True
                            event = "LS_FIRST" if j == 0 else "LS_BACKTRACK"
                            line_j = j
                            alpha = a
                            trial_for_row = trial
                            profile_rows[-1]["accepted"] = True
                            accepted_alpha = a
                            w = np.asarray(trial["w"])
                            lam = np.asarray(trial["lam"])
                            accepted_candidate = True
                            break
                    diagnostic_alphas = [1.0, 0.8] + [0.5**j for j in range(1, params.m_ls + 1)]
                    for j in range(0, params.m_ls + 1):
                        diagnostic_alphas.append(params.gamma**j)
                    for a in sorted({round(float(value), 15) for value in diagnostic_alphas if value > 0}, reverse=True):
                        if a in seen_profile_alphas:
                            continue
                        trial = _trial(problem, w if accepted else previous_w, lam if accepted else previous_lam, direction, rk, a, params, restore=True)
                        if accepted:
                            # The algorithm state has moved after acceptance; recompute diagnostics from z_k.
                            trial = _trial(problem, previous_w, previous_lam, direction, rk, a, params, restore=True)
                        append_profile_row(a, "diagnostic", trial, actual_trial=False)
                        if accepted_alpha is not None and abs(a - accepted_alpha) <= 1e-14:
                            profile_rows[-1]["accepted"] = True
                    profile_rows.sort(key=lambda row: float(row["alpha"]), reverse=True)
                    if profile_rows and output_dir is not None and profiles_written < params.profile_limit_per_run:
                        if any(bool(row["accepted"]) and int(row["line_search_j"]) > 0 for row in profile_rows) or profiles_written == 0:
                            profile_dir = output_dir / "results" / "raw" / "line_profiles"
                            name = f"{problem.problem_id}_{method}_{candidate_name}_k{k}.csv".replace("/", "_")
                            _write_csv_union(profile_dir / name, profile_rows)
                            profiles_written += 1
                    if accepted:
                        break

            if not accepted_candidate:
                if not theta_updated and invalid_direction_seen:
                    rho_k = math.nan
                    theta_next, theta_event = update_theta(theta_current, math.nan, params)
                    theta_updated = True
                w, lam, eg_stats = eg_fallback(problem, w, lam, rk, params, deadline)
                projection_calls += int(eg_stats["projection_calls"])
                event = "EG_FALLBACK"
            if theta_updated:
                theta_k = float(theta_next)

        step_time = perf_counter() - start
        cumulative += step_time
        r_next = problem.residual_norm(w, lam)
        obj = problem.objective(w)
        row = _base_row(problem, method, k, event, r_next, obj, step_time, cumulative, params)
        if trial_for_row is not None:
            compat_norm = float(trial_for_row["compat_norm"])
            compat_ratio = float(trial_for_row["compat_ratio"])
            compat_threshold_value = float(trial_for_row["compat_threshold"])
            compat_effective_ratio = float(trial_for_row["compat_effective_ratio"])
            residual_ratio = float(trial_for_row["residual_ratio"])
            num_active_blocks = int(trial_for_row["num_active_blocks"])
            sorted_gap = float(trial_for_row["min_sorted_u_gap"])
        else:
            geom = problem.geometry(w, lam)
            num_active_blocks = int(geom["num_active_blocks"])
            sorted_gap = float(geom["min_sorted_u_gap"])
        row.update(
            {
                "line_search_j": line_j,
                "alpha": alpha,
                "full_trial_accepted": full_accepted,
                "reject_reason_full": reject_reason,
                "compat_norm": compat_norm,
                "compat_ratio": compat_ratio,
                "compat_threshold": compat_threshold_value,
                "compat_effective_ratio": compat_effective_ratio,
                "residual_ratio_trial": residual_ratio,
                "eg_inner_iters": int(eg_stats["eg_inner_iters"]),
                "eg_backtracks": int(eg_stats["eg_backtracks"]),
                "eg_fallback_status": eg_stats.get("eg_fallback_status", ""),
                "eg_target_residual": eg_stats.get("eg_target_residual", ""),
                "eg_final_ratio": eg_stats.get("eg_final_ratio", ""),
                "eg_target_met": eg_stats.get("eg_target_met", ""),
                "cg_iters": cg_iters,
                "cg_residual": cg_residual,
                "linear_residual_abs": linear_residual_abs,
                "linear_forcing_bound": linear_forcing_bound,
                "linear_forcing_ratio": linear_forcing_ratio,
                "linear_forcing_effective_bound": linear_forcing_effective_bound,
                "linear_forcing_effective_ratio": linear_forcing_effective_ratio,
                "forcing_floor_active": forcing_floor_active,
                "hvp_calls": hvp_calls,
                "projection_calls": projection_calls,
                "num_active_blocks": num_active_blocks,
                "min_sorted_u_gap": sorted_gap,
                "step_norm_w": float(np.linalg.norm(w - previous_w)),
                "step_norm_lambda": float(np.linalg.norm(lam - previous_lam)),
                "termination_reason": "",
                "spd_probe_min": spd_probe_min,
                "candidate_piece": candidate_piece,
                "theta_k": theta_current,
                "mu_k": mu_k,
                "rho_k": rho_k,
                "theta_next": theta_next,
                "theta_event": theta_event,
                "use_adaptive_theta": params.use_adaptive_theta,
            }
        )
        rows.append(row)
        if event == "FAIL" or not math.isfinite(r_next):
            stopped = True
            break
    if not stopped:
        rk = problem.residual_norm(w, lam)
        row = _base_row(problem, method, max_outer, "FAIL", rk, problem.objective(w), 0.0, cumulative, params)
        row.update(_empty_step_fields(params, theta_k=theta_k, theta_next=theta_k))
        row["termination_reason"] = "max_outer"
        rows.append(row)
    return rows


def allowed_trace_events(rows: list[dict[str, object]]) -> bool:
    active = [row for row in rows if row.get("event_type") not in {"INIT", "STOP"}]
    return all(str(row.get("event_type")) in ACCEPTED_EVENTS for row in active)
