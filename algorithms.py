"""Algorithms and trace logging for restored-line-search SSN experiments."""

from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Iterator
import csv
import hashlib
from itertools import combinations
import math
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
from scipy.optimize import minimize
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
    projector_cut_geometry,
)
from .spectral import SpectralProblem


Array = np.ndarray

ACCEPTED_EVENTS = {
    "SSN_FULL",
    "LS_FIRST",
    "LS_BACKTRACK",
    "EG_FALLBACK",
    "PPA_FALLBACK",
    "CAPR_DIRECT_ACCEPT",
    "CAPR_PPA_INNER_ACCEPT",
    "STAGNATION_EG_OVERRIDE",
    "PRECISION_SWITCH",
    "FAIL",
}

ARMIJO_LINE_METHODS = {
    "hybrid_line_armijo",
    "hybrid_line_capped",
    "hybrid_line_small_filter",
    "hybrid_line_stagnation_eg",
    "hybrid_line_precision",
    "hybrid_line_auto",
    "hybrid_line_auto_v2",
}
LINE_SEARCH_METHODS = ARMIJO_LINE_METHODS | {
    "hybrid_line_fixed",
    "hybrid_line_residual_only",
    "hybrid_line_compat_only",
}
STAGNATION_METHODS = {
    "hybrid_line_stagnation_eg",
    "hybrid_line_precision",
    "hybrid_line_auto",
    "hybrid_line_auto_v2",
}
BLOCK_PPA_METHODS = {"hybrid_ppa_block_inner"}
CAPR_METHODS = {
    "hybrid_capr_direct",
    "hybrid_capr_warmstart",
}
PPA_METHODS = {
    "hybrid_ppa_one_shot",
    "hybrid_ppa_inner",
} | BLOCK_PPA_METHODS | CAPR_METHODS
FULL_STEP_METHODS = {"hybrid_full", "ssn_always_full"} | PPA_METHODS


@dataclass
class AlgorithmParams:
    rho_E: float = 0.5
    rho_N: float = 0.9
    c_pi: float = 1.0
    gamma: float = 0.5
    m_ls: int = 10
    eta_N: float = 1.0
    eta_ls: float = 1e-3
    # Productive line-search safeguards.  They are inactive unless the
    # corresponding line-search method is selected.
    rho_cap: float = 0.97
    alpha_prod: float = 2.0**-6
    rho_small: float = 0.97
    # Automatic stagnation detection and recovery.
    stagnation_window: int = 20
    stagnation_damped_fraction: float = 0.8
    stagnation_ratio_threshold: float = 0.95
    stagnation_target_factor: float = 10.0
    stagnation_cooldown: int = 20
    stagnation_eg_rho: float = 0.5
    stagnation_strict_eg_rho: float = 0.2
    stagnation_strict_eg_calls: int = 3
    precision_block_ratio: float = 100.0
    precision_compat_ratio: float = 10.0
    precision_cg_rtol: float = 1e-11
    precision_cg_atol: float = 1e-14
    precision_forcing_abs_floor: float = 1e-14
    precision_projector_tol: float = 1e-12
    precision_max_projector_candidates: int = 256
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
    use_ssn0516_mu: bool = True
    ssn0516_kappa0: float = 1.0
    ssn0516_kappa_min: float = 1e-16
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
    compat_abs_tol: float = 1e-14
    projector_tol: float = 1e-10
    # Exact enumeration is exponential in the number of weakly active cuts.
    # If the number of free cuts is at most max_free_cuts_full_enum, all
    # candidates K with support(nu) subset K subset active_cuts are tried.
    # Otherwise, a prioritized budgeted schedule is used.
    max_free_cuts_full_enum: int = 16
    max_projector_candidates: int = 128
    objective_ref: float | None = None
    profile_limit_per_run: int = 4
    write_trial_log: bool = False
    ppa_kappa1: float = 1.0
    ppa_beta: float = 0.5
    ppa_c: float = 1.0
    # Optional mixed PPA forcing: ||G|| <= min(c*mu_w^-2, rel*r_k, quad*r_k^2).
    # Leave rel/quad as None to recover the original c*mu_w^-2 certificate.
    ppa_target_rel: float | None = None
    ppa_target_quad: float | None = None
    # Optional summable PPA forcing term:
    # ||G|| <= eps0 / (j + 1)^(1 + delta), where j is the PPA index used by
    # the caller. Leave eps0 as None to disable this extra cap.
    ppa_target_summable_eps0: float | None = None
    ppa_target_summable_delta: float = 0.1
    # Optional block metric.  When set, mu_lambda is kept independent of mu_w.
    ppa_mu_lambda: float | None = None
    ppa_mu_use_fallback_count: bool = False
    ppa_reject_failed_certificate: bool = True
    # Optional weak residual envelope for accepting a PPA fallback state:
    # r_{k+1} <= (1 + xi_k) max_{i in window} r_i + eps_k.
    # A nonpositive window disables this check.
    ppa_envelope_window: int = 0
    ppa_envelope_xi0: float = 0.0
    ppa_envelope_delta: float = 0.1
    ppa_envelope_eps0: float = 0.0
    ppa_max_inner_iters: int = 20
    ppa_use_one_shot_init: bool = True
    ppa_escalate_to_inner: bool = False
    ppa_cg_rtol: float = 1e-9
    ppa_cg_atol: float = 1e-12
    ppa_cg_maxiter: int | None = None
    ppa_armijo_c: float = 1e-4
    ppa_line_search_shrink: float = 0.5
    ppa_min_line_search_step: float = 1e-8
    # Optional PPA retry loop.  When max_attempts > 1, failed PPA
    # certificates/envelopes are retried with larger inner budgets and mu.
    ppa_retry_max_attempts: int = 1
    ppa_retry_gamma_mu: float = 2.0
    ppa_retry_inner_growth: float = 2.0
    ppa_retry_exhausted_to_eg: bool = False
    ppa_retry_fixed_target: bool = False
    ppa_inner_abs_floor: float = 0.0
    ppa_retry_robust_phase: bool = False
    ppa_robust_maxiter: int = 100
    # CAPR: certified approximation-proximal repair.  These options are only
    # used by CAPR methods and leave existing SSN/PPA defaults unchanged.
    capr_sigma_grid: tuple[float, ...] = (0.0, 1e-4, 1e-2, 1.0)
    capr_max_model_iters: int = 8
    capr_max_model_ls: int = 20
    capr_model_grad_rtol: float = 1e-3
    capr_model_grad_floor: float = 1e-12
    capr_warm_start_ppa_inner: bool = True
    capr_use_best_actual_psi_start: bool = True
    capr_mu_profile: str = "fixed"
    capr_mu_fixed: float = 2e-3
    capr_mu_base: float = 2e-3
    capr_mu_floor: float = 1e-8
    capr_mu_retry_cap: float = 2e-2
    capr_c_mu: float = 100.0
    capr_switch_threshold: float = 1e-6
    capr_switch_mu_small: float = 2e-3
    capr_switch_c_mu: float = 100.0
    capr_max_retry: int = 5
    capr_gamma_mu: float = 2.0
    capr_inner_budget_growth: float = 2.0
    capr_eta_profile: str = "mixed"
    capr_eta_floor: float = 1e-12
    capr_theta_rel: float = 1e-1
    capr_theta_mu: float = 1e-1
    capr_theta_quad: float = 1e1
    capr_summable_c0: float = 1e-2
    capr_summable_delta: float = 0.25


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


@dataclass
class PPAResult:
    w: Array
    lam: Array
    mu: float
    mu_lambda: float
    alpha: float
    residual_norm: float
    ppa_residual: float
    target: float
    accepted: bool
    inner_iters: int
    cg_iters_total: int
    line_search_backtracks: int
    projection_calls: int
    status: str
    mode: str
    target_summable: float = math.inf
    envelope_bound: float = math.inf
    envelope_passed: bool = True
    envelope_xi: float = 0.0
    envelope_eps: float = 0.0


@dataclass
class CAPRModelCandidate:
    w: Array
    step: Array
    sigma: float
    model_status: str
    model_iters: int
    model_value: float
    model_grad_norm: float
    actual_ppa_residual: float = math.inf
    actual_eta: float = math.inf
    actual_psi: float = math.inf
    mismatch_norm: float = math.inf
    cert_bound: float = math.inf
    lambda_actual: Array | None = None
    accepted: bool = False


@dataclass
class CAPRResult:
    accepted: bool
    event_type: str
    ppa: PPAResult | None
    retry: int
    sigma: float | str
    model_status: str
    model_iters: int
    model_grad_norm: float
    candidate_count: int
    direct_accepted: bool
    warm_start_used: bool
    best_actual_psi: float
    mismatch_norm: float
    cert_bound: float
    projection_calls: int
    status: str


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


def initial_kappa(params: AlgorithmParams) -> float:
    return float(max(params.ssn0516_kappa0, params.ssn0516_kappa_min))


def update_ssn0516_kappa(kappa_k: float, rho_k: float, params: AlgorithmParams) -> tuple[float, str]:
    if not math.isfinite(rho_k):
        return float(max(25.0 * kappa_k, params.ssn0516_kappa_min)), "KAPPA_FAILSAFE"
    if rho_k >= 1e-1:
        return float(max(0.5 * kappa_k, params.ssn0516_kappa_min)), "KAPPA_DECREASE"
    if rho_k >= 1e-6:
        return float(max(1.2 * kappa_k, params.ssn0516_kappa_min)), "KAPPA_INCREASE_MILD"
    return float(max(25.0 * kappa_k, params.ssn0516_kappa_min)), "KAPPA_INCREASE_STRONG"


def regularization_mu(
    rk: float,
    theta_k: float,
    params: AlgorithmParams,
    *,
    d: int | None = None,
    kappa_k: float | None = None,
) -> float:
    if params.use_ssn0516_mu:
        if d is None:
            raise ValueError("d is required when use_ssn0516_mu=True")
        kappa = initial_kappa(params) if kappa_k is None else float(kappa_k)
        return float(max((float(d) / 5.0) * kappa * rk, params.mu_min))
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


def apply_hs_jacobian_fast(h: Array, result: ProjectionResult) -> Array:
    """Apply the same HS-Jacobian as projection.apply_hs_jacobian, vectorized over blocks.

    This is an implementation-only speedup. It does not import or call the
    SSN_0516 optimizer; it just replaces the Python loop over projection blocks
    with reduceat/repeat on the sorted coordinates.
    """
    h_vec = np.asarray(h, dtype=float).reshape(-1)
    if h_vec.size != result.value.size:
        raise ValueError("dimension mismatch in projector derivative")
    h_sorted = h_vec[result.sorted_indices]
    starts = np.fromiter((start for start, _ in result.blocks), dtype=np.int64)
    ends = np.fromiter((end for _, end in result.blocks), dtype=np.int64)
    sizes = ends - starts
    if starts.size == 0:
        return np.zeros_like(h_vec)
    means = np.add.reduceat(h_sorted, starts) / sizes
    derivative_sorted = h_sorted - np.repeat(means, sizes)
    out = np.empty_like(derivative_sorted)
    out[result.sorted_indices] = derivative_sorted
    return out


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
    kappa_k: float | None = None,
) -> DirectionResult:
    """Compute the regularized reduced-Schur SSN direction by matrix-free CG."""
    r1, r2, current_proj = problem.residual_parts(w, lam)
    proj = projector if projector is not None else current_proj
    B = problem.loss.grad_matrix(w)  # rows are base-loss gradients; ridge is in the Hessian/R1 terms
    d = problem.d
    theta = initial_theta(params) if theta_k is None else clip_theta(theta_k, params)
    mu = regularization_mu(rk, theta, params, d=d, kappa_k=kappa_k)
    hvp_calls = 0

    def p(v: Array) -> Array:
        return apply_hs_jacobian_fast(v, proj)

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


def linearization_residual_diagnostics(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    direction: DirectionResult,
) -> dict[str, float]:
    """Return exact fixed-projector linearization residual diagnostics.

    The implementation stores directions in the sign convention
    ``z_next = z - direction``.  Thus ``J * direction - R`` has the same norm as
    ``R + J * d_math`` when ``d_math`` denotes the actual update displacement.
    """
    r1, r2, _ = problem.residual_parts(w, lam)
    B = problem.loss.grad_matrix(w)

    def p(v: Array) -> Array:
        return apply_hs_jacobian_fast(v, direction.projection)

    j1d = problem.loss.hessian_weighted_matvec(w, lam, direction.dw) + B.T @ direction.dlam
    j2d = direction.dlam - p(direction.dlam + B @ direction.dw)
    reg_residual = np.concatenate(
        [
            j1d + direction.mu * direction.dw - r1,
            j2d + direction.mu * direction.dlam - r2,
        ]
    )
    unreg_residual = np.concatenate([j1d - r1, j2d - r2])
    direction_norm = float(math.hypot(float(np.linalg.norm(direction.dw)), float(np.linalg.norm(direction.dlam))))
    return {
        "direction_norm": direction_norm,
        "regularized_linear_residual_abs_exact": float(np.linalg.norm(reg_residual)),
        "unregularized_linear_residual_abs": float(np.linalg.norm(unreg_residual)),
        "mu_direction_norm": float(abs(direction.mu) * direction_norm),
    }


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
    lam_restored = proj_trial.value
    residual_raw_trial = problem.residual_norm(w_raw, lam_raw)
    residual_restored_trial = problem.residual_norm(w_raw, lam_restored)
    residual_trial = problem.residual_norm(w_raw, lam_trial)
    delta_pi = proj_trial.value - direction.projection.value - apply_hs_jacobian_fast(u_trial - u, direction.projection)
    compat_norm = float(np.linalg.norm(delta_pi))
    compat_ratio = compat_norm / max(rk * rk, 1e-300)
    threshold = compatibility_threshold(rk, params)
    compat_effective_ratio = compat_norm / max(threshold, np.finfo(float).tiny)
    return {
        "w": w_raw,
        "lam": lam_trial,
        "lam_raw": lam_raw,
        "lam_restored": lam_restored,
        "residual_norm": residual_trial,
        "raw_trial_residual_norm": residual_raw_trial,
        "restored_trial_residual_norm": residual_restored_trial,
        "residual_ratio": residual_trial / max(rk, 1e-300),
        "compat_norm": compat_norm,
        "compat_ratio": compat_ratio,
        "compat_threshold": threshold,
        "compat_effective_ratio": compat_effective_ratio,
        "alpha": alpha,
        "projection_calls": 1,
        "num_active_blocks": proj_trial.num_active_blocks,
        "pava_min_block_size": min((end - start for start, end in proj_trial.blocks), default=0),
        "pava_max_block_size": max((end - start for start, end in proj_trial.blocks), default=0),
        "num_active_cumulative_constraints": len(active_prefix_cuts(proj_trial, tol=params.projector_tol)),
        "min_sorted_u_gap": min_sorted_gap(u_trial),
        "restoration_correction_norm": float(np.linalg.norm(lam_raw - lam_restored)),
    }


def _reason(compat_pass: bool, residual_pass: bool) -> str:
    if compat_pass and residual_pass:
        return "none"
    if not compat_pass and not residual_pass:
        return "both"
    if not compat_pass:
        return "compatibility"
    return "residual"


def _line_residual_pass(
    method: str,
    residual_trial: float,
    rk: float,
    alpha: float,
    params: AlgorithmParams,
) -> bool:
    if method == "hybrid_line_compat_only":
        return True
    if method == "hybrid_line_capped":
        armijo_bound = (1.0 - params.eta_ls * alpha) * rk
        return residual_trial <= min(armijo_bound, params.rho_cap * rk)
    if method == "hybrid_line_small_filter":
        if alpha >= params.alpha_prod:
            return residual_trial <= (1.0 - params.eta_ls * alpha) * rk
        return residual_trial <= params.rho_small * rk
    if method in ARMIJO_LINE_METHODS:
        return residual_trial <= (1.0 - params.eta_ls * alpha) * rk
    return residual_trial <= params.rho_N * rk


def _stagnation_diagnostics(
    residual_history: list[float],
    event_history: list[str],
    compat_history: list[float],
    *,
    rk: float,
    r1_norm: float,
    r2_norm: float,
    params: AlgorithmParams,
) -> dict[str, float | bool | str]:
    window = max(1, int(params.stagnation_window))
    if len(event_history) < window or len(residual_history) < window + 1:
        return {
            "detected": False,
            "damped_detected": False,
            "precision_hint": False,
            "window_ratio": math.nan,
            "damped_fraction": math.nan,
            "compat_window_max": math.nan,
            "reason": "",
        }
    recent_events = event_history[-window:]
    window_ratio = rk / max(float(residual_history[-window - 1]), np.finfo(float).tiny)
    damped_fraction = sum(event == "LS_BACKTRACK" for event in recent_events) / window
    recent_compat = [abs(float(value)) for value in compat_history[-window:] if math.isfinite(float(value))]
    compat_window_max = max(recent_compat, default=math.nan)
    detected = bool(
        rk > params.stagnation_target_factor * params.tol
        and window_ratio > params.stagnation_ratio_threshold
    )
    damped_detected = bool(detected and damped_fraction >= params.stagnation_damped_fraction)
    block_plateau = r2_norm > params.precision_block_ratio * max(r1_norm, np.finfo(float).tiny)
    compat_unstable = bool(math.isfinite(compat_window_max) and compat_window_max > params.precision_compat_ratio)
    precision_hint = bool(detected and (damped_detected or block_plateau or compat_unstable))
    reasons = []
    if damped_detected:
        reasons.append("damped_window")
    if detected and block_plateau:
        reasons.append("r2_dominant")
    if detected and compat_unstable:
        reasons.append("compat_unstable")
    return {
        "detected": detected,
        "damped_detected": damped_detected,
        "precision_hint": precision_hint,
        "window_ratio": float(window_ratio),
        "damped_fraction": float(damped_fraction),
        "compat_window_max": float(compat_window_max),
        "reason": "+".join(reasons),
    }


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
        "spectrum_type": str(problem.metadata.get("spectrum", "")).split(":", 1)[0],
        "n": problem.n,
        "d": problem.d,
        "kappa": problem.metadata.get("kappa", ""),
        "tau_tie": problem.metadata.get("tau_tie", ""),
        "lambda_reg": problem.metadata.get("reg", ""),
        "outlier_or_flip": problem.metadata.get("outlier_or_flip", ""),
    }
    return meta


def _cutoff_gap(problem: SpectralProblem, w: Array) -> float:
    losses_desc = np.sort(problem.losses(w))[::-1]
    if losses_desc.size <= 1:
        return math.inf
    spectrum = str(problem.metadata.get("spectrum", "")).lower()
    if spectrum.startswith("topk:"):
        frac = float(spectrum.split(":", 1)[1])
        cutoff = max(1, int(math.ceil(frac * losses_desc.size)))
    elif spectrum.startswith("cvar:"):
        alpha = float(spectrum.split(":", 1)[1])
        cutoff = max(1, int(math.ceil(max(1.0 - alpha, 1.0 / losses_desc.size) * losses_desc.size)))
    elif spectrum in {"max_loss", "max", "maxloss"}:
        cutoff = 1
    else:
        sigma = np.asarray(problem.sigma, dtype=float)
        jumps = np.where(np.abs(np.diff(sigma)) > 1e-12 * max(1.0, float(np.linalg.norm(sigma, ord=np.inf))))[0]
        if jumps.size == 0:
            return float(np.min(np.abs(np.diff(losses_desc))))
        gaps = [abs(float(losses_desc[j] - losses_desc[j + 1])) for j in jumps if j + 1 < losses_desc.size]
        return float(min(gaps)) if gaps else math.inf
    if cutoff <= 0 or cutoff >= losses_desc.size:
        return math.inf
    return abs(float(losses_desc[cutoff - 1] - losses_desc[cutoff]))


def _state_diagnostics(problem: SpectralProblem, w: Array, lam: Array, params: AlgorithmParams) -> dict[str, object]:
    r1, r2, proj = problem.residual_parts(w, lam)
    feasibility = feasibility_violations(lam, problem.sigma)
    blocks = tuple(proj.blocks)
    block_sizes = [int(end - start) for start, end in blocks]
    cut_geom = projector_cut_geometry(proj, tol=params.projector_tol)
    losses_desc = np.sort(problem.losses(w))[::-1]
    loss_gap = float(np.min(np.abs(np.diff(losses_desc)))) if losses_desc.size > 1 else math.inf
    return {
        "residual_block1_norm": float(np.linalg.norm(r1)),
        "residual_block2_norm": float(np.linalg.norm(r2)),
        "lambda_feasibility_violation": float(feasibility["max"]),
        "lambda_min": float(np.min(lam)) if lam.size else math.nan,
        "lambda_max": float(np.max(lam)) if lam.size else math.nan,
        "lambda_sum": float(np.sum(lam)),
        "pava_num_blocks": int(len(blocks)),
        "pava_min_block_size": int(min(block_sizes)) if block_sizes else 0,
        "pava_max_block_size": int(max(block_sizes)) if block_sizes else 0,
        "num_active_cumulative_constraints": int(len(cut_geom["active_cuts"])),
        "normal_cell_margin_proxy": float(_cutoff_gap(problem, w)),
        "loss_sorted_min_gap": loss_gap,
        "loss_sorted_cutoff_gap": float(_cutoff_gap(problem, w)),
    }


def _mu_strategy(params: AlgorithmParams) -> str:
    if params.use_ssn0516_mu:
        return "ssn0516_kappa_residual"
    if params.use_adaptive_theta:
        return "adaptive_theta_residual"
    return "fixed_scale_residual"


def _empty_step_fields(
    params: AlgorithmParams,
    theta_k: float | str = "",
    theta_next: float | str = "",
    kappa_mu_k: float | str = "",
    kappa_mu_next: float | str = "",
) -> dict[str, object]:
    return {
        "line_search_j": "",
        "alpha": "",
        "full_trial_accepted": "",
        "reject_reason_full": "",
        "compat_norm": "",
        "compat_ratio": "",
        "compat_threshold": "",
        "compat_effective_ratio": "",
        "residual_test_passed": "",
        "residual_ratio_trial": "",
        "full_trial_residual_norm": "",
        "raw_trial_residual_norm": "",
        "restored_trial_residual_norm": "",
        "residual_ratio_after_step": "",
        "best_residual_so_far": "",
        "eg_inner_iters": 0,
        "eg_backtracks": 0,
        "eg_fallback_status": "",
        "eg_target_residual": "",
        "eg_final_ratio": "",
        "eg_target_met": "",
        "ppa_mu": "",
        "ppa_alpha": "",
        "ppa_residual": "",
        "ppa_target": "",
        "ppa_target_summable": "",
        "ppa_envelope_bound": "",
        "ppa_envelope_passed": "",
        "ppa_envelope_xi": "",
        "ppa_envelope_eps": "",
        "ppa_residual_scaled": "",
        "ppa_inner_iters": 0,
        "ppa_cg_iters_total": 0,
        "ppa_line_search_backtracks": 0,
        "ppa_status": "",
        "ppa_mode": "",
        "accepted_ppa_tolerance": "",
        "ppa_retry_attempts": 0,
        "ppa_retry_status": "",
        "ppa_retry_final_reject_reason": "",
        "capr_event": "",
        "capr_retry": "",
        "capr_sigma": "",
        "capr_model_status": "",
        "capr_model_iters": 0,
        "capr_model_grad_norm": "",
        "capr_candidate_count": 0,
        "capr_actual_G_norm": "",
        "capr_actual_G_over_eta": "",
        "capr_mismatch_norm": "",
        "capr_cert_bound": "",
        "capr_cert_bound_over_eta": "",
        "capr_actual_psi": "",
        "capr_direct_accepted": "",
        "capr_warm_start_used": "",
        "capr_status": "",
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
        "projection_calls_total": "",
        "candidate_tests": 0,
        "candidate_tests_total": "",
        "num_active_blocks": "",
        "pava_num_blocks": "",
        "pava_min_block_size": "",
        "pava_max_block_size": "",
        "num_active_cumulative_constraints": "",
        "min_sorted_u_gap": "",
        "loss_sorted_min_gap": "",
        "loss_sorted_cutoff_gap": "",
        "normal_cell_margin_proxy": "",
        "step_norm_w": "",
        "step_norm_lambda": "",
        "newton_direction_norm": "",
        "restoration_correction_norm": "",
        "lambda_feasibility_violation": "",
        "lambda_min": "",
        "lambda_max": "",
        "lambda_sum": "",
        "termination_reason": "",
        "spd_probe_min": "",
        "candidate_piece": "",
        "theta_k": theta_k,
        "mu_k": "",
        "rho_k": "",
        "theta_next": theta_next,
        "theta_event": "THETA_UNCHANGED",
        "use_adaptive_theta": params.use_adaptive_theta,
        "use_ssn0516_mu": params.use_ssn0516_mu,
        "mu_strategy": _mu_strategy(params),
        "kappa_mu_k": kappa_mu_k,
        "kappa_mu_next": kappa_mu_next,
        "kappa_mu_event": "KAPPA_UNCHANGED",
        "stagnation_detected": False,
        "stagnation_trigger_reason": "",
        "stagnation_trigger_count": 0,
        "stagnation_window_ratio": "",
        "stagnation_damped_fraction": "",
        "stagnation_compat_window_max": "",
        "stagnation_eg_override": False,
        "precision_switch": False,
        "current_cg_rtol": params.cg_rtol,
        "current_projector_tol": params.projector_tol,
        "active_rho_E": params.rho_E,
        "strict_eg_active": False,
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
            "residual_test_passed": "",
            "residual_ratio_trial": "",
            "full_trial_residual_norm": "",
            "raw_trial_residual_norm": "",
            "restored_trial_residual_norm": "",
            "residual_ratio_after_step": "",
            "best_residual_so_far": r,
            "eg_inner_iters": 0,
            "eg_backtracks": 0,
            "eg_fallback_status": "",
            "eg_target_residual": "",
            "eg_final_ratio": "",
            "eg_target_met": "",
            "ppa_mu": "",
            "ppa_alpha": "",
            "ppa_residual": "",
            "ppa_target": "",
            "ppa_target_summable": "",
            "ppa_envelope_bound": "",
            "ppa_envelope_passed": "",
            "ppa_envelope_xi": "",
            "ppa_envelope_eps": "",
            "ppa_residual_scaled": "",
            "ppa_inner_iters": 0,
            "ppa_cg_iters_total": 0,
            "ppa_line_search_backtracks": 0,
            "ppa_status": "",
            "ppa_mode": "",
            "accepted_ppa_tolerance": "",
            "ppa_retry_attempts": 0,
            "ppa_retry_status": "",
            "ppa_retry_final_reject_reason": "",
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
            "projection_calls_total": 1,
            "candidate_tests": 0,
            "candidate_tests_total": 0,
            "num_active_blocks": problem.geometry(w, lam)["num_active_blocks"],
            "pava_num_blocks": "",
            "pava_min_block_size": "",
            "pava_max_block_size": "",
            "num_active_cumulative_constraints": "",
            "min_sorted_u_gap": problem.geometry(w, lam)["min_sorted_u_gap"],
            "loss_sorted_min_gap": "",
            "loss_sorted_cutoff_gap": "",
            "normal_cell_margin_proxy": "",
            "step_norm_w": 0.0,
            "step_norm_lambda": 0.0,
            "newton_direction_norm": 0.0,
            "restoration_correction_norm": 0.0,
            "lambda_feasibility_violation": "",
            "lambda_min": "",
            "lambda_max": "",
            "lambda_sum": "",
            "termination_reason": "",
            "spd_probe_min": "",
            "candidate_piece": "",
            "theta_k": initial_theta(params),
            "mu_k": "",
            "rho_k": "",
            "theta_next": initial_theta(params),
            "theta_event": "THETA_UNCHANGED",
            "use_adaptive_theta": params.use_adaptive_theta,
            "use_ssn0516_mu": params.use_ssn0516_mu,
            "mu_strategy": _mu_strategy(params),
            "kappa_mu_k": initial_kappa(params),
            "kappa_mu_next": initial_kappa(params),
            "kappa_mu_event": "KAPPA_UNCHANGED",
            "stagnation_detected": False,
            "stagnation_trigger_reason": "",
            "stagnation_trigger_count": 0,
            "stagnation_window_ratio": "",
            "stagnation_damped_fraction": "",
            "stagnation_compat_window_max": "",
            "stagnation_eg_override": False,
            "precision_switch": False,
            "current_cg_rtol": params.cg_rtol,
            "current_projector_tol": params.projector_tol,
            "active_rho_E": params.rho_E,
            "strict_eg_active": False,
        }
    )
    row.update(_state_diagnostics(problem, w, lam, params))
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




def ppa_mu(k: int, params: AlgorithmParams) -> float:
    beta = float(params.ppa_beta)
    return float(max(params.ppa_kappa1 * float(k + 1) ** beta, params.mu_min))


def ppa_multiplier_mu(k: int, params: AlgorithmParams, mu_w: float) -> float:
    if params.ppa_mu_lambda is None:
        return float(mu_w)
    _ = k
    return float(max(float(params.ppa_mu_lambda), params.mu_min))


def ppa_target_summable(k: int, params: AlgorithmParams) -> float:
    if params.ppa_target_summable_eps0 is None:
        return math.inf
    eps0 = float(params.ppa_target_summable_eps0)
    if eps0 < 0.0:
        raise ValueError("ppa_target_summable_eps0 must be nonnegative")
    delta = float(params.ppa_target_summable_delta)
    return float(eps0 / max(float(k + 1) ** (1.0 + delta), np.finfo(float).tiny))


def ppa_target(mu_w: float, rk: float | None, params: AlgorithmParams, k: int | None = None) -> float:
    mu_w = float(max(mu_w, np.finfo(float).tiny))
    target = float(params.ppa_c * mu_w ** -2)
    if rk is not None and math.isfinite(float(rk)):
        rk_float = float(rk)
        if params.ppa_target_rel is not None:
            target = min(target, float(params.ppa_target_rel) * rk_float)
        if params.ppa_target_quad is not None:
            target = min(target, float(params.ppa_target_quad) * rk_float * rk_float)
    if k is not None:
        target = min(target, ppa_target_summable(int(k), params))
    return float(max(target, 0.0))


def ppa_target_practical(mu_w: float, rk: float | None, params: AlgorithmParams, k: int | None = None) -> float:
    target = ppa_target(mu_w, rk, params, k)
    floor = float(params.ppa_inner_abs_floor)
    if floor > 0.0:
        target = max(target, floor)
    return float(target)


def ppa_residual_envelope(    residual_history: list[float],
    k: int,
    params: AlgorithmParams,
) -> tuple[float, bool, float, float]:
    window = int(params.ppa_envelope_window)
    if window <= 0:
        return math.inf, True, 0.0, 0.0
    finite_history = [float(v) for v in residual_history[-window:] if math.isfinite(float(v))]
    if not finite_history:
        return math.inf, True, 0.0, 0.0
    delta = float(params.ppa_envelope_delta)
    denom = max(float(k + 1) ** (1.0 + delta), np.finfo(float).tiny)
    xi = float(params.ppa_envelope_xi0) / denom
    eps = float(params.ppa_envelope_eps0) / denom
    bound = (1.0 + max(xi, 0.0)) * max(finite_history) + max(eps, 0.0)
    return float(bound), True, float(xi), float(eps)


def ppa_retry_attempt_params(params: AlgorithmParams, ppa_index: int, attempt: int) -> AlgorithmParams:
    attempt = max(0, int(attempt))
    if attempt == 0:
        return params
    beta = float(params.ppa_beta)
    index_scale = max(float(ppa_index + 1) ** beta, np.finfo(float).tiny)
    mu_trial = ppa_mu(ppa_index, params) * (float(params.ppa_retry_gamma_mu) ** attempt)
    inner_trial = int(math.ceil(max(1.0, float(params.ppa_max_inner_iters)) * (float(params.ppa_retry_inner_growth) ** attempt)))
    return replace(
        params,
        ppa_kappa1=float(mu_trial / index_scale),
        ppa_max_inner_iters=max(1, inner_trial),
    )

def ppa_projected_multiplier(
    problem: SpectralProblem,
    w: Array,
    lam_old: Array,
    mu_lambda: float,
) -> tuple[Array, ProjectionResult]:
    alpha = 1.0 / max(float(mu_lambda), np.finfo(float).tiny)
    proj = problem.project_lambda(lam_old + alpha * problem.losses(w))
    return proj.value, proj


def ppa_reduced_gradient(
    problem: SpectralProblem,
    w: Array,
    w_old: Array,
    lam_old: Array,
    mu_w: float,
    mu_lambda: float | None = None,
) -> tuple[Array, Array, ProjectionResult]:
    mu_lam = float(mu_w if mu_lambda is None else mu_lambda)
    lam, proj = ppa_projected_multiplier(problem, w, lam_old, mu_lam)
    grad = float(mu_w) * (w - w_old) + problem.loss.weighted_grad(w, lam)
    return grad, lam, proj


def ppa_hessian_matvec(
    problem: SpectralProblem,
    w: Array,
    lam_old: Array,
    mu_w: float,
    v: Array,
    lam: Array | None = None,
    proj: ProjectionResult | None = None,
    mu_lambda: float | None = None,
) -> Array:
    mu_lam = float(mu_w if mu_lambda is None else mu_lambda)
    if lam is None or proj is None:
        lam, proj = ppa_projected_multiplier(problem, w, lam_old, mu_lam)
    B = problem.loss.grad_matrix(w)
    bv = B @ v
    return float(mu_w) * v + problem.loss.hessian_weighted_matvec(w, lam, v) + (B.T @ apply_hs_jacobian_fast(bv, proj)) / max(mu_lam, np.finfo(float).tiny)


def ppa_objective(
    problem: SpectralProblem,
    w: Array,
    w_old: Array,
    lam_old: Array,
    mu_w: float,
    mu_lambda: float | None = None,
) -> float:
    mu_w = float(mu_w)
    mu_lam = float(mu_w if mu_lambda is None else mu_lambda)
    alpha = 1.0 / max(mu_lam, np.finfo(float).tiny)
    losses = problem.losses(w)
    y = lam_old + alpha * losses
    proj = problem.project_lambda(y)
    dist_sq = float(np.linalg.norm(y - proj.value) ** 2)
    envelope = 0.5 * mu_lam * float(y @ y) - 0.5 * mu_lam * dist_sq - 0.5 * mu_lam * float(lam_old @ lam_old)
    return float(0.5 * mu_w * np.linalg.norm(w - w_old) ** 2 + problem.loss.ridge_value(w) + envelope)


def ppa_reduced_residual_norm(problem: SpectralProblem, w: Array, w_old: Array, lam: Array, mu_w: float) -> float:
    return float(np.linalg.norm(float(mu_w) * (w - w_old) + problem.loss.weighted_grad(w, lam)))


def _cg_solve_ppa(operator: LinearOperator, rhs: Array, params: AlgorithmParams) -> tuple[Array, int, int]:
    cg_iters = 0

    def callback(_: Array) -> None:
        nonlocal cg_iters
        cg_iters += 1

    maxiter = params.ppa_cg_maxiter or max(20, 5 * rhs.size)
    try:
        sol, info = cg(operator, rhs, rtol=params.ppa_cg_rtol, atol=params.ppa_cg_atol, maxiter=maxiter, callback=callback)
    except TypeError:
        sol, info = cg(operator, rhs, tol=params.ppa_cg_rtol, maxiter=maxiter, callback=callback)
    return np.asarray(sol, dtype=float), int(cg_iters), int(info)


def ppa_fallback_one_shot(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    k: int,
    params: AlgorithmParams,
    rk: float | None = None,
    target_override: float | None = None,
) -> PPAResult:
    w_old = np.asarray(w, dtype=float).copy()
    lam_old = np.asarray(lam, dtype=float).copy()
    mu_w = ppa_mu(k, params)
    mu_lam = ppa_multiplier_mu(k, params, mu_w)
    alpha = 1.0 / max(mu_lam, np.finfo(float).tiny)
    lam_bar, proj = ppa_projected_multiplier(problem, w_old, lam_old, mu_lam)
    B = problem.loss.grad_matrix(w_old)
    rhs = -problem.loss.weighted_grad(w_old, lam_bar)

    def matvec(v: Array) -> Array:
        return float(mu_w) * v + problem.loss.hessian_weighted_matvec(w_old, lam_bar, v) + alpha * (B.T @ apply_hs_jacobian_fast(B @ v, proj))

    operator = LinearOperator((problem.d, problem.d), matvec=matvec, dtype=float)
    step, cg_iters, info = _cg_solve_ppa(operator, rhs, params)
    status = "PPA_ONESHOT_SUCCESS" if info == 0 else f"PPA_ONESHOT_CG_INFO_{info}"
    if info != 0 or not np.all(np.isfinite(step)):
        step = rhs / max(mu_w, np.finfo(float).tiny)
        status = "PPA_ONESHOT_GRADIENT_FALLBACK"
    w_new = w_old + step
    lam_new = problem.project_lambda(lam_old + alpha * problem.losses(w_new)).value
    ppa_residual = ppa_reduced_residual_norm(problem, w_new, w_old, lam_new, mu_w)
    if target_override is None:
        target = ppa_target_practical(mu_w, rk, params, k)
    else:
        target = float(max(float(target_override), 0.0))
    residual_norm = problem.residual_norm(w_new, lam_new)
    return PPAResult(
        w=w_new,
        lam=lam_new,
        mu=mu_w,
        mu_lambda=mu_lam,
        alpha=alpha,
        residual_norm=residual_norm,
        ppa_residual=ppa_residual,
        target=target,
        accepted=bool(ppa_residual <= target),
        inner_iters=1,
        cg_iters_total=cg_iters,
        line_search_backtracks=0,
        projection_calls=2,
        status=status,
        mode="one_shot",
        target_summable=ppa_target_summable(k, params),
    )

def ppa_fallback_inner(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    k: int,
    params: AlgorithmParams,
    rk: float | None = None,
    target_override: float | None = None,
    initial_w: Array | None = None,
) -> PPAResult:
    w_old = np.asarray(w, dtype=float).copy()
    lam_old = np.asarray(lam, dtype=float).copy()
    mu_w = ppa_mu(k, params)
    mu_lam = ppa_multiplier_mu(k, params, mu_w)
    alpha = 1.0 / max(mu_lam, np.finfo(float).tiny)
    if target_override is None:
        target = ppa_target_practical(mu_w, rk, params, k)
    else:
        target = float(max(float(target_override), 0.0))
    projection_calls = 0
    cg_iters_total = 0
    backtracks = 0
    status = "PPA_INNER_MAX_INNER"
    if initial_w is not None:
        w_init = np.asarray(initial_w, dtype=float).copy()
        if w_init.shape == w_old.shape and np.all(np.isfinite(w_init)):
            w_cur = w_init
        else:
            w_cur = w_old.copy()
            status = "PPA_INNER_BAD_WARM_START"
    elif params.ppa_use_one_shot_init:
        one = ppa_fallback_one_shot(problem, w_old, lam_old, k, params, rk, target_override=target)
        w_cur = one.w.copy()
        projection_calls += one.projection_calls
        cg_iters_total += one.cg_iters_total
        backtracks += one.line_search_backtracks
        if one.accepted:
            return PPAResult(
                w=one.w,
                lam=one.lam,
                mu=one.mu,
                mu_lambda=one.mu_lambda,
                alpha=one.alpha,
                residual_norm=one.residual_norm,
                ppa_residual=one.ppa_residual,
                target=one.target,
                accepted=True,
                inner_iters=1,
                cg_iters_total=cg_iters_total,
                line_search_backtracks=backtracks,
                projection_calls=projection_calls,
                status="PPA_INNER_ONESHOT_ACCEPTED",
                mode="inner",
                target_summable=ppa_target_summable(k, params),
            )
    else:
        w_cur = w_old.copy()

    inner_done = 0
    for inner in range(max(1, int(params.ppa_max_inner_iters))):
        inner_done = inner + 1
        G, lam_cur, proj = ppa_reduced_gradient(problem, w_cur, w_old, lam_old, mu_w, mu_lam)
        projection_calls += 1
        Gnorm = float(np.linalg.norm(G))
        if not math.isfinite(Gnorm):
            status = "PPA_INNER_NONFINITE"
            break
        if Gnorm <= target:
            status = "PPA_INNER_SUCCESS"
            break

        def matvec(v: Array) -> Array:
            return ppa_hessian_matvec(problem, w_cur, lam_old, mu_w, v, lam_cur, proj, mu_lam)

        operator = LinearOperator((problem.d, problem.d), matvec=matvec, dtype=float)
        step, cg_iters, info = _cg_solve_ppa(operator, -G, params)
        cg_iters_total += cg_iters
        if info != 0 or not np.all(np.isfinite(step)):
            step = -G / max(mu_w, np.finfo(float).tiny)
            status = f"PPA_INNER_CG_FALLBACK_{info}"
        descent = float(G @ step)
        if not math.isfinite(descent) or descent >= 0.0:
            step = -G / max(mu_w, np.finfo(float).tiny)
            descent = float(G @ step)
            status = "PPA_INNER_GRADIENT_DESCENT_FALLBACK"

        psi0 = ppa_objective(problem, w_cur, w_old, lam_old, mu_w, mu_lam)
        accepted_step = False
        step_size = 1.0
        while step_size >= params.ppa_min_line_search_step:
            w_trial = w_cur + step_size * step
            psi_trial = ppa_objective(problem, w_trial, w_old, lam_old, mu_w, mu_lam)
            projection_calls += 1
            if math.isfinite(psi_trial) and psi_trial <= psi0 + params.ppa_armijo_c * step_size * descent:
                w_cur = w_trial
                accepted_step = True
                break
            step_size *= params.ppa_line_search_shrink
            backtracks += 1
        if not accepted_step:
            w_cur = w_cur + params.ppa_min_line_search_step * step
            status = "PPA_INNER_MIN_STEP"

    lam_new = problem.project_lambda(lam_old + alpha * problem.losses(w_cur)).value
    projection_calls += 1
    ppa_residual = ppa_reduced_residual_norm(problem, w_cur, w_old, lam_new, mu_w)
    accepted = bool(ppa_residual <= target)
    if accepted and not status.startswith("PPA_INNER_ONESHOT"):
        status = "PPA_INNER_SUCCESS"
    residual_norm = problem.residual_norm(w_cur, lam_new)
    return PPAResult(
        w=w_cur,
        lam=lam_new,
        mu=mu_w,
        mu_lambda=mu_lam,
        alpha=alpha,
        residual_norm=residual_norm,
        ppa_residual=ppa_residual,
        target=target,
        accepted=accepted,
        inner_iters=inner_done,
        cg_iters_total=cg_iters_total,
        line_search_backtracks=backtracks,
        projection_calls=projection_calls,
        status=status,
        mode="inner",
        target_summable=ppa_target_summable(k, params),
    )


def ppa_fallback_lbfgs(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    k: int,
    params: AlgorithmParams,
    rk: float | None = None,
    target_override: float | None = None,
    initial_w: Array | None = None,
) -> PPAResult:
    w_old = np.asarray(w, dtype=float).copy()
    lam_old = np.asarray(lam, dtype=float).copy()
    mu_w = ppa_mu(k, params)
    mu_lam = ppa_multiplier_mu(k, params, mu_w)
    alpha = 1.0 / max(mu_lam, np.finfo(float).tiny)
    if target_override is None:
        target = ppa_target_practical(mu_w, rk, params, k)
    else:
        target = float(max(float(target_override), 0.0))
    if initial_w is None:
        x0 = w_old.copy()
    else:
        x0 = np.asarray(initial_w, dtype=float).copy()
        if x0.shape != w_old.shape or not np.all(np.isfinite(x0)):
            x0 = w_old.copy()
    evals = 0

    def fun_and_grad(x: Array) -> tuple[float, Array]:
        nonlocal evals
        evals += 1
        value = ppa_objective(problem, x, w_old, lam_old, mu_w, mu_lam)
        grad, _, _ = ppa_reduced_gradient(problem, x, w_old, lam_old, mu_w, mu_lam)
        if not math.isfinite(float(value)) or not np.all(np.isfinite(grad)):
            value = np.finfo(float).max
            grad = np.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        return float(value), np.asarray(grad, dtype=float)

    gtol = max(float(target), float(params.ppa_cg_atol), np.finfo(float).eps)
    try:
        result = minimize(
            fun_and_grad,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": max(1, int(params.ppa_robust_maxiter)), "gtol": gtol, "ftol": 0.0, "maxls": 50},
        )
        w_new = np.asarray(result.x, dtype=float)
        nit = int(getattr(result, "nit", 0))
        status_code = int(getattr(result, "status", -1))
        status = "PPA_ROBUST_SUCCESS" if bool(getattr(result, "success", False)) else f"PPA_ROBUST_STATUS_{status_code}"
    except Exception as exc:
        w_new = x0.copy()
        nit = 0
        status = f"PPA_ROBUST_EXCEPTION_{type(exc).__name__}"
    if not np.all(np.isfinite(w_new)):
        w_new = x0.copy()
        status = "PPA_ROBUST_NONFINITE"
    lam_new = problem.project_lambda(lam_old + alpha * problem.losses(w_new)).value
    ppa_residual = ppa_reduced_residual_norm(problem, w_new, w_old, lam_new, mu_w)
    accepted = bool(ppa_residual <= target)
    if accepted:
        status = "PPA_ROBUST_SUCCESS"
    residual_norm = problem.residual_norm(w_new, lam_new)
    return PPAResult(
        w=w_new,
        lam=lam_new,
        mu=mu_w,
        mu_lambda=mu_lam,
        alpha=alpha,
        residual_norm=residual_norm,
        ppa_residual=ppa_residual,
        target=target,
        accepted=accepted,
        inner_iters=nit,
        cg_iters_total=0,
        line_search_backtracks=0,
        projection_calls=2 * evals + 1,
        status=status,
        mode="robust",
        target_summable=ppa_target_summable(k, params),
    )


def capr_choose_mu(rk: float, retry: int, params: AlgorithmParams) -> float:
    profile = str(params.capr_mu_profile).lower()
    rk_float = float(rk)
    if profile == "fixed":
        mu0 = float(params.capr_mu_fixed)
    elif profile == "clip":
        mu0 = max(float(params.capr_mu_floor), min(float(params.capr_mu_base), float(params.capr_c_mu) * rk_float))
    elif profile == "switch":
        if rk_float > float(params.capr_switch_threshold):
            mu0 = float(params.capr_switch_mu_small)
        else:
            mu0 = max(float(params.capr_mu_floor), min(float(params.capr_mu_base), float(params.capr_switch_c_mu) * rk_float))
    else:
        raise ValueError(f"unknown capr_mu_profile={params.capr_mu_profile}")
    mu_retry = mu0 * (float(params.capr_gamma_mu) ** max(0, int(retry)))
    return float(max(float(params.capr_mu_floor), min(float(params.capr_mu_retry_cap), mu_retry)))


def capr_choose_eta(rk: float, mu: float, k: int, params: AlgorithmParams) -> float:
    rk_float = float(rk)
    mu_float = float(max(mu, np.finfo(float).tiny))
    summable = float(params.capr_summable_c0) / max(float(k + 1) ** (1.0 + float(params.capr_summable_delta)), np.finfo(float).tiny)
    profile = str(params.capr_eta_profile).lower()
    if profile == "linear":
        raw = min(float(params.capr_theta_rel) * rk_float, float(params.capr_theta_mu) * mu_float * rk_float, summable)
    elif profile == "quadratic":
        raw = min(float(params.capr_theta_rel) * rk_float, float(params.capr_theta_quad) * rk_float * rk_float, summable)
    elif profile == "mixed":
        raw = min(float(params.capr_theta_rel) * rk_float, float(params.capr_theta_mu) * mu_float * rk_float, summable)
        if rk_float >= 1e-7:
            raw = min(raw, float(params.capr_theta_quad) * rk_float * rk_float)
    else:
        raise ValueError(f"unknown capr_eta_profile={params.capr_eta_profile}")
    return float(max(float(params.capr_eta_floor), raw, 0.0))


def _capr_params_for_mu(params: AlgorithmParams, mu: float, retry: int) -> AlgorithmParams:
    inner = int(math.ceil(max(1.0, float(params.ppa_max_inner_iters)) * (float(params.capr_inner_budget_growth) ** max(0, int(retry)))))
    return replace(
        params,
        ppa_beta=0.0,
        ppa_kappa1=float(mu),
        ppa_mu_lambda=float(mu),
        ppa_max_inner_iters=max(1, inner),
        ppa_reject_failed_certificate=True,
    )


def capr_model_value(
    problem: SpectralProblem,
    s: Array,
    w_old: Array,
    lam_old: Array,
    ell_old: Array,
    grad_old: Array,
    ridge_grad_old: Array,
    ridge_value_old: float,
    mu: float,
    sigma: float,
) -> float:
    s = np.asarray(s, dtype=float)
    mu_float = float(max(mu, np.finfo(float).tiny))
    ell_tilde = ell_old + grad_old @ s
    lam_tilde = problem.project_lambda(lam_old + ell_tilde / mu_float).value
    prox = 0.5 * mu_float * float(s @ s)
    ridge_model = float(ridge_value_old + ridge_grad_old @ s + 0.5 * s @ problem.loss.ridge_hessian_matvec(s))
    max_term = float(lam_tilde @ ell_tilde - 0.5 * mu_float * np.linalg.norm(lam_tilde - lam_old) ** 2)
    cubic = (float(sigma) / 3.0) * float(np.linalg.norm(s) ** 3)
    return float(prox + ridge_model + max_term + cubic)


def capr_model_grad(
    problem: SpectralProblem,
    s: Array,
    lam_old: Array,
    ell_old: Array,
    grad_old: Array,
    ridge_grad_old: Array,
    mu: float,
    sigma: float,
) -> tuple[Array, Array, Array]:
    s = np.asarray(s, dtype=float)
    mu_float = float(max(mu, np.finfo(float).tiny))
    ell_tilde = ell_old + grad_old @ s
    lam_tilde = problem.project_lambda(lam_old + ell_tilde / mu_float).value
    grad = mu_float * s + ridge_grad_old + problem.loss.ridge_hessian_matvec(s) + grad_old.T @ lam_tilde
    ns = float(np.linalg.norm(s))
    if float(sigma) > 0.0 and ns > 0.0:
        grad = grad + float(sigma) * ns * s
    return np.asarray(grad, dtype=float), lam_tilde, ell_tilde


def solve_capr_model_candidate(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    rk: float,
    mu: float,
    sigma: float,
    params: AlgorithmParams,
) -> CAPRModelCandidate:
    w_old = np.asarray(w, dtype=float).copy()
    lam_old = np.asarray(lam, dtype=float).copy()
    ell_old = problem.losses(w_old)
    grad_old = problem.loss.grad_matrix(w_old)
    ridge_grad_old = problem.loss.ridge_grad(w_old)
    ridge_value_old = problem.loss.ridge_value(w_old)
    s0 = np.zeros(problem.d, dtype=float)
    grad_tol = max(float(params.capr_model_grad_rtol) * float(rk), float(params.capr_model_grad_floor))
    evals = 0

    def fun_and_grad(s: Array) -> tuple[float, Array]:
        nonlocal evals
        evals += 1
        value = capr_model_value(problem, s, w_old, lam_old, ell_old, grad_old, ridge_grad_old, ridge_value_old, mu, sigma)
        grad, _, _ = capr_model_grad(problem, s, lam_old, ell_old, grad_old, ridge_grad_old, mu, sigma)
        if not math.isfinite(float(value)) or not np.all(np.isfinite(grad)):
            value = np.finfo(float).max
            grad = np.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        return float(value), np.asarray(grad, dtype=float)

    try:
        result = minimize(
            fun_and_grad,
            s0,
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": max(1, int(params.capr_max_model_iters)),
                "gtol": grad_tol,
                "ftol": 0.0,
                "maxls": max(1, int(params.capr_max_model_ls)),
            },
        )
        s = np.asarray(result.x, dtype=float)
        status_code = int(getattr(result, "status", -1))
        status = "CAPR_MODEL_SUCCESS" if bool(getattr(result, "success", False)) else f"CAPR_MODEL_STATUS_{status_code}"
        nit = int(getattr(result, "nit", evals))
    except Exception as exc:
        s = s0.copy()
        status = f"CAPR_MODEL_EXCEPTION_{type(exc).__name__}"
        nit = 0
    if not np.all(np.isfinite(s)):
        s = s0.copy()
        status = "CAPR_MODEL_NONFINITE"
    value, grad = fun_and_grad(s)
    grad_norm = float(np.linalg.norm(grad))
    if grad_norm <= grad_tol:
        status = "CAPR_MODEL_GRAD_SMALL"
    return CAPRModelCandidate(
        w=w_old + s,
        step=s,
        sigma=float(sigma),
        model_status=status,
        model_iters=max(1, int(nit)),
        model_value=float(value),
        model_grad_norm=grad_norm,
    )


def certify_capr_candidate(
    problem: SpectralProblem,
    candidate: CAPRModelCandidate,
    w_old: Array,
    lam_old: Array,
    mu: float,
    eta: float,
) -> CAPRModelCandidate:
    mu_float = float(max(mu, np.finfo(float).tiny))
    lam_actual = problem.project_lambda(lam_old + problem.losses(candidate.w) / mu_float).value
    actual_grad = mu_float * (candidate.w - w_old) + problem.loss.weighted_grad(candidate.w, lam_actual)
    actual_norm = float(np.linalg.norm(actual_grad))
    ell_old = problem.losses(w_old)
    grad_old = problem.loss.grad_matrix(w_old)
    ridge_grad_old = problem.loss.ridge_grad(w_old)
    model_grad, _, _ = capr_model_grad(problem, candidate.step, lam_old, ell_old, grad_old, ridge_grad_old, mu_float, candidate.sigma)
    ns = float(np.linalg.norm(candidate.step))
    model_without_cubic = model_grad.copy()
    if candidate.sigma > 0.0 and ns > 0.0:
        model_without_cubic = model_without_cubic - float(candidate.sigma) * ns * candidate.step
    mismatch = float(np.linalg.norm(actual_grad - model_without_cubic))
    candidate.actual_ppa_residual = actual_norm
    candidate.actual_eta = float(eta)
    candidate.actual_psi = ppa_objective(problem, candidate.w, w_old, lam_old, mu_float, mu_float)
    candidate.mismatch_norm = mismatch
    candidate.cert_bound = float(candidate.model_grad_norm + float(candidate.sigma) * ns * ns + mismatch)
    candidate.lambda_actual = lam_actual
    candidate.accepted = bool(actual_norm <= float(eta))
    return candidate


def capr_repair_step(
    problem: SpectralProblem,
    w: Array,
    lam: Array,
    k: int,
    params: AlgorithmParams,
    rk: float,
    *,
    direct_only: bool = False,
) -> CAPRResult:
    w_old = np.asarray(w, dtype=float).copy()
    lam_old = np.asarray(lam, dtype=float).copy()
    candidate_count = 0
    projection_calls = 0
    last_candidate: CAPRModelCandidate | None = None
    warm_start_enabled = bool(params.capr_warm_start_ppa_inner) and not direct_only

    for retry in range(max(0, int(params.capr_max_retry)) + 1):
        mu = capr_choose_mu(float(rk), retry, params)
        eta = capr_choose_eta(float(rk), mu, k, params)
        psi_current = ppa_objective(problem, w_old, w_old, lam_old, mu, mu)
        best_start: Array | None = None
        best_actual_psi = math.inf
        best_candidate: CAPRModelCandidate | None = None
        for sigma in tuple(float(v) for v in params.capr_sigma_grid):
            candidate_count += 1
            cand = solve_capr_model_candidate(problem, w_old, lam_old, float(rk), mu, sigma, params)
            cand = certify_capr_candidate(problem, cand, w_old, lam_old, mu, eta)
            projection_calls += 4
            last_candidate = cand
            if cand.accepted and cand.lambda_actual is not None:
                ppa = PPAResult(
                    w=np.asarray(cand.w, dtype=float).copy(),
                    lam=np.asarray(cand.lambda_actual, dtype=float).copy(),
                    mu=mu,
                    mu_lambda=mu,
                    alpha=1.0 / max(mu, np.finfo(float).tiny),
                    residual_norm=problem.residual_norm(cand.w, cand.lambda_actual),
                    ppa_residual=cand.actual_ppa_residual,
                    target=eta,
                    accepted=True,
                    inner_iters=cand.model_iters,
                    cg_iters_total=0,
                    line_search_backtracks=0,
                    projection_calls=projection_calls,
                    status="CAPR_DIRECT_CERTIFIED",
                    mode="capr_direct",
                    target_summable=math.inf,
                )
                return CAPRResult(
                    accepted=True,
                    event_type="CAPR_DIRECT_ACCEPT",
                    ppa=ppa,
                    retry=retry,
                    sigma=sigma,
                    model_status=cand.model_status,
                    model_iters=cand.model_iters,
                    model_grad_norm=cand.model_grad_norm,
                    candidate_count=candidate_count,
                    direct_accepted=True,
                    warm_start_used=False,
                    best_actual_psi=cand.actual_psi,
                    mismatch_norm=cand.mismatch_norm,
                    cert_bound=cand.cert_bound,
                    projection_calls=projection_calls,
                    status="CAPR_DIRECT_ACCEPT",
                )
            if warm_start_enabled and math.isfinite(cand.actual_psi) and cand.actual_psi < best_actual_psi:
                best_actual_psi = float(cand.actual_psi)
                best_start = np.asarray(cand.w, dtype=float).copy()
                best_candidate = cand

        if warm_start_enabled:
            warm_start_used = bool(best_start is not None and (not params.capr_use_best_actual_psi_start or best_actual_psi <= psi_current))
            if not warm_start_used:
                best_start = None
            attempt_params = _capr_params_for_mu(params, mu, retry)
            ppa = ppa_fallback_inner(problem, w_old, lam_old, k, attempt_params, float(rk), target_override=eta, initial_w=best_start)
            projection_calls += int(ppa.projection_calls)
            if ppa.accepted and ppa.ppa_residual <= eta:
                cand_for_stats = best_candidate or last_candidate
                return CAPRResult(
                    accepted=True,
                    event_type="CAPR_PPA_INNER_ACCEPT",
                    ppa=ppa,
                    retry=retry,
                    sigma=(cand_for_stats.sigma if cand_for_stats is not None else ""),
                    model_status=(cand_for_stats.model_status if cand_for_stats is not None else ""),
                    model_iters=(cand_for_stats.model_iters if cand_for_stats is not None else 0),
                    model_grad_norm=(cand_for_stats.model_grad_norm if cand_for_stats is not None else math.nan),
                    candidate_count=candidate_count,
                    direct_accepted=False,
                    warm_start_used=warm_start_used,
                    best_actual_psi=best_actual_psi,
                    mismatch_norm=(cand_for_stats.mismatch_norm if cand_for_stats is not None else math.nan),
                    cert_bound=(cand_for_stats.cert_bound if cand_for_stats is not None else math.nan),
                    projection_calls=projection_calls,
                    status="CAPR_PPA_INNER_ACCEPT",
                )

    cand_for_stats = last_candidate
    return CAPRResult(
        accepted=False,
        event_type="CAPR_FAIL",
        ppa=None,
        retry=max(0, int(params.capr_max_retry)),
        sigma=(cand_for_stats.sigma if cand_for_stats is not None else ""),
        model_status=(cand_for_stats.model_status if cand_for_stats is not None else ""),
        model_iters=(cand_for_stats.model_iters if cand_for_stats is not None else 0),
        model_grad_norm=(cand_for_stats.model_grad_norm if cand_for_stats is not None else math.nan),
        candidate_count=candidate_count,
        direct_accepted=False,
        warm_start_used=False,
        best_actual_psi=(cand_for_stats.actual_psi if cand_for_stats is not None else math.nan),
        mismatch_norm=(cand_for_stats.mismatch_norm if cand_for_stats is not None else math.nan),
        cert_bound=(cand_for_stats.cert_bound if cand_for_stats is not None else math.nan),
        projection_calls=projection_calls,
        status="CAPR_FAIL",
    )


def run_method(
    problem: SpectralProblem,
    method: str,
    params: AlgorithmParams,
    output_dir: Path | None = None,
    initial_w: Array | None = None,
    initial_lam: Array | None = None,
    restore_initial: bool = True,
    final_state: dict[str, Array] | None = None,
) -> list[dict[str, object]]:
    """Run one method and return a list of trace rows."""
    if method == "hybrid":
        method = "hybrid_full"
    w = np.zeros(problem.d, dtype=float) if initial_w is None else np.asarray(initial_w, dtype=float).copy()
    if w.size != problem.d:
        raise ValueError("initial_w has incompatible dimension")
    # Pseudocode line 1: restore the initial multiplier if necessary.
    lam_seed = problem.sigma.copy() if initial_lam is None else np.asarray(initial_lam, dtype=float).copy()
    if lam_seed.size != problem.n:
        raise ValueError("initial_lam has incompatible dimension")
    lam = problem.restored_lambda(w, lam_seed).value if restore_initial else lam_seed
    rows = [_initial_row(problem, method, w, lam, params)]
    cumulative = 0.0
    initial_residual = rows[0]["residual_norm"]
    best_residual = float(initial_residual)
    projection_calls_total = int(rows[0].get("projection_calls", 0) or 0)
    candidate_tests_total = 0
    residual_history = [float(initial_residual)]
    event_history: list[str] = []
    compat_history: list[float] = []
    precision_active = False
    current_cg_rtol = float(params.cg_rtol)
    current_cg_atol = float(params.cg_atol)
    current_forcing_abs_floor = float(params.forcing_abs_floor)
    current_projector_tol = float(params.projector_tol)
    current_max_projector_candidates = int(params.max_projector_candidates)
    stagnation_trigger_count = 0
    last_stagnation_trigger_k = -10**9
    strict_eg_remaining = 0
    # Match the paper-facing reports: terminate only at an absolute residual
    # target, not a looser relative tolerance.
    tol = params.tol
    deadline = perf_counter() + params.time_limit if params.time_limit and params.time_limit > 0 else None
    profiles_written = 0
    trial_log_rows: list[dict[str, object]] = []
    ppa_fallback_count = 0
    theta_k = initial_theta(params)
    kappa_mu_k = initial_kappa(params)

    if method == "eg_only":
        max_outer = max(params.max_outer, 1)
    else:
        max_outer = params.max_outer

    stopped = False
    for k in range(max_outer):
        rk = problem.residual_norm(w, lam)
        if rk <= tol:
            row = _base_row(problem, method, k, "STOP", rk, problem.objective(w), 0.0, cumulative, params)
            row.update(_empty_step_fields(params, theta_k=theta_k, theta_next=theta_k, kappa_mu_k=kappa_mu_k, kappa_mu_next=kappa_mu_k))
            row.update(_state_diagnostics(problem, w, lam, replace(params, projector_tol=current_projector_tol)))
            best_residual = min(best_residual, float(rk))
            row["best_residual_so_far"] = best_residual
            row["projection_calls_total"] = projection_calls_total
            row["candidate_tests_total"] = candidate_tests_total
            row["current_cg_rtol"] = current_cg_rtol
            row["current_projector_tol"] = current_projector_tol
            row["stagnation_trigger_count"] = stagnation_trigger_count
            row["termination_reason"] = "residual_tolerance"
            rows.append(row)
            stopped = True
            break
        if deadline is not None and perf_counter() >= deadline:
            row = _base_row(problem, method, k, "FAIL", rk, problem.objective(w), 0.0, cumulative, params)
            row.update(_empty_step_fields(params, theta_k=theta_k, theta_next=theta_k, kappa_mu_k=kappa_mu_k, kappa_mu_next=kappa_mu_k))
            row.update(_state_diagnostics(problem, w, lam, replace(params, projector_tol=current_projector_tol)))
            best_residual = min(best_residual, float(rk))
            row["best_residual_so_far"] = best_residual
            row["projection_calls_total"] = projection_calls_total
            row["candidate_tests_total"] = candidate_tests_total
            row["current_cg_rtol"] = current_cg_rtol
            row["current_projector_tol"] = current_projector_tol
            row["stagnation_trigger_count"] = stagnation_trigger_count
            row["termination_reason"] = "time_limit"
            rows.append(row)
            stopped = True
            break

        state_at_start = _state_diagnostics(
            problem,
            w,
            lam,
            replace(params, projector_tol=current_projector_tol),
        )
        stagnation = _stagnation_diagnostics(
            residual_history,
            event_history,
            compat_history,
            rk=float(rk),
            r1_norm=float(state_at_start["residual_block1_norm"]),
            r2_norm=float(state_at_start["residual_block2_norm"]),
            params=params,
        )
        trigger_eligible = k - last_stagnation_trigger_k >= max(1, int(params.stagnation_cooldown))
        force_eg_override = False
        force_eg_event = "STAGNATION_EG_OVERRIDE"
        precision_switch_this_iter = False
        stagnation_trigger_reason = ""
        override_rho: float | None = None

        if method in STAGNATION_METHODS and trigger_eligible:
            if method == "hybrid_line_stagnation_eg" and bool(stagnation["damped_detected"]):
                stagnation_trigger_count += 1
                last_stagnation_trigger_k = k
                force_eg_override = True
                override_rho = params.stagnation_eg_rho
                stagnation_trigger_reason = str(stagnation["reason"]) or "damped_window"
            elif method == "hybrid_line_precision" and bool(stagnation["precision_hint"]) and not precision_active:
                stagnation_trigger_count += 1
                last_stagnation_trigger_k = k
                precision_active = True
                precision_switch_this_iter = True
                stagnation_trigger_reason = str(stagnation["reason"]) or "precision_plateau"
            elif method in {"hybrid_line_auto", "hybrid_line_auto_v2"} and bool(stagnation["damped_detected"]):
                stagnation_trigger_count += 1
                last_stagnation_trigger_k = k
                stagnation_trigger_reason = str(stagnation["reason"]) or "damped_window"
                force_eg_override = True
                if stagnation_trigger_count == 1:
                    override_rho = params.stagnation_eg_rho
                elif stagnation_trigger_count == 2:
                    precision_active = True
                    precision_switch_this_iter = True
                    force_eg_event = "PRECISION_SWITCH"
                    override_rho = params.stagnation_eg_rho
                else:
                    strict_eg_remaining = max(strict_eg_remaining, int(params.stagnation_strict_eg_calls))
                    override_rho = params.stagnation_strict_eg_rho
            elif method == "hybrid_line_auto_v2" and bool(stagnation["precision_hint"]) and not precision_active:
                stagnation_trigger_count += 1
                last_stagnation_trigger_k = k
                precision_active = True
                precision_switch_this_iter = True
                stagnation_trigger_reason = str(stagnation["reason"]) or "precision_plateau"

        if precision_active:
            current_cg_rtol = min(current_cg_rtol, float(params.precision_cg_rtol))
            current_cg_atol = min(current_cg_atol, float(params.precision_cg_atol))
            current_forcing_abs_floor = min(current_forcing_abs_floor, float(params.precision_forcing_abs_floor))
            current_projector_tol = min(current_projector_tol, float(params.precision_projector_tol))
            current_max_projector_candidates = max(
                current_max_projector_candidates,
                int(params.precision_max_projector_candidates),
            )
        strict_eg_active = strict_eg_remaining > 0
        active_rho_E = (
            float(override_rho)
            if override_rho is not None
            else (float(params.stagnation_strict_eg_rho) if strict_eg_active else float(params.rho_E))
        )
        active_params = replace(
            params,
            rho_E=active_rho_E,
            cg_rtol=current_cg_rtol,
            cg_atol=current_cg_atol,
            forcing_abs_floor=current_forcing_abs_floor,
            projector_tol=current_projector_tol,
            max_projector_candidates=current_max_projector_candidates,
        )

        start = perf_counter()
        previous_w = w.copy()
        previous_lam = lam.copy()
        theta_current = theta_k
        kappa_mu_current = kappa_mu_k
        kappa_mu_next: float | str = kappa_mu_current
        kappa_mu_event = "KAPPA_UNCHANGED"
        projection_calls = 0
        candidate_tests = 0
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
        residual_test_passed: bool | str = ""
        full_trial_residual_norm: float | str = ""
        eg_stats: dict[str, int | float | str | bool] = {
            "eg_inner_iters": 0,
            "eg_backtracks": 0,
            "projection_calls": 0,
            "eg_fallback_status": "",
            "eg_target_residual": "",
            "eg_final_ratio": "",
            "eg_target_met": "",
        }
        ppa_stats: dict[str, int | float | str | bool] = {
            "ppa_mu": "",
            "ppa_mu_lambda": "",
            "ppa_alpha": "",
            "ppa_residual": "",
            "ppa_target": "",
            "ppa_target_summable": "",
            "ppa_envelope_bound": "",
            "ppa_envelope_passed": "",
            "ppa_envelope_xi": "",
            "ppa_envelope_eps": "",
            "ppa_residual_scaled": "",
            "ppa_inner_iters": 0,
            "ppa_cg_iters_total": 0,
            "ppa_line_search_backtracks": 0,
            "ppa_status": "",
            "ppa_mode": "",
            "accepted_ppa_tolerance": "",
            "ppa_retry_attempts": 0,
            "ppa_retry_status": "",
            "ppa_retry_final_reject_reason": "",
            "projection_calls": 0,
        }
        capr_stats: dict[str, int | float | str | bool] = {
            "capr_event": "",
            "capr_retry": "",
            "capr_sigma": "",
            "capr_model_status": "",
            "capr_model_iters": 0,
            "capr_model_grad_norm": "",
            "capr_candidate_count": 0,
            "capr_actual_G_norm": "",
            "capr_actual_G_over_eta": "",
            "capr_mismatch_norm": "",
            "capr_cert_bound": "",
            "capr_cert_bound_over_eta": "",
            "capr_actual_psi": "",
            "capr_direct_accepted": "",
            "capr_warm_start_used": "",
            "capr_status": "",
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

        if method == "eg_only" or force_eg_override:
            w, lam, eg_stats = eg_fallback(problem, w, lam, rk, active_params, deadline)
            event = "EG_FALLBACK" if method == "eg_only" else force_eg_event
            projection_calls += int(eg_stats["projection_calls"])
            if strict_eg_active:
                strict_eg_remaining = max(0, strict_eg_remaining - 1)
        else:
            accepted_candidate = False
            theta_updated = False
            invalid_direction_seen = False
            projection_calls += 1  # candidate set construction uses one projector evaluation.
            for candidate_name, projector in candidate_projectors(
                problem,
                w,
                lam,
                tol=active_params.projector_tol,
                max_free_cuts_full_enum=active_params.max_free_cuts_full_enum,
                max_projector_candidates=active_params.max_projector_candidates,
            ):
                candidate_tests += 1
                direction = compute_direction(
                    problem,
                    w,
                    lam,
                    rk,
                    active_params,
                    projector,
                    candidate_name,
                    theta_k=theta_current,
                    kappa_k=kappa_mu_current,
                )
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
                    theta_next, theta_event = update_theta(theta_current, float(rho_k), active_params)
                    if active_params.use_ssn0516_mu:
                        kappa_mu_next, kappa_mu_event = update_ssn0516_kappa(kappa_mu_current, float(rho_k), active_params)
                    theta_updated = True

                full_trial = _trial(
                    problem,
                    w,
                    lam,
                    direction,
                    rk,
                    1.0,
                    active_params,
                    restore=(method != "hybrid_no_restoration"),
                )
                projection_calls += int(full_trial["projection_calls"])
                if method == "ssn_always_full":
                    actual_compat_pass = float(full_trial["compat_effective_ratio"]) <= 1.0
                    compat_pass = True
                    residual_pass = True
                    full_accepted = True
                    reject_reason = "always_accept"
                else:
                    actual_compat_pass = float(full_trial["compat_effective_ratio"]) <= 1.0
                    compat_pass = True
                    if method not in {"hybrid_line_residual_only", "hybrid_no_restoration"}:
                        compat_pass = actual_compat_pass
                    residual_pass = _line_residual_pass(
                        method,
                        float(full_trial["residual_norm"]),
                        float(rk),
                        1.0,
                        active_params,
                    )
                    full_accepted = bool(compat_pass and residual_pass)
                    reject_reason = _reason(compat_pass, residual_pass)
                if active_params.write_trial_log:
                    lin_diag = linearization_residual_diagnostics(problem, w, lam, direction)
                    trial_log_rows.append(
                        {
                            "problem_id": problem.problem_id,
                            "seed": problem.seed,
                            "method": method,
                            "k": k,
                            "candidate_piece": candidate_name,
                            "r_k": float(rk),
                            "compat_norm": float(full_trial["compat_norm"]),
                            "compat_ratio": float(full_trial["compat_ratio"]),
                            "compat_threshold": float(full_trial["compat_threshold"]),
                            "compat_effective_ratio": float(full_trial["compat_effective_ratio"]),
                            "raw_trial_residual_norm": float(full_trial["raw_trial_residual_norm"]),
                            "restored_trial_residual_norm": float(full_trial["restored_trial_residual_norm"]),
                            "raw_trial_quadratic_ratio": float(full_trial["raw_trial_residual_norm"]) / max(float(rk) * float(rk), 1e-300),
                            "restored_trial_quadratic_ratio": float(full_trial["restored_trial_residual_norm"]) / max(float(rk) * float(rk), 1e-300),
                            "residual_ratio_trial": float(full_trial["residual_ratio"]),
                            "compat_pass": bool(actual_compat_pass),
                            "algorithm_compat_pass": bool(compat_pass),
                            "residual_pass": bool(residual_pass),
                            "accepted": bool(full_accepted),
                            "reject_reason": reject_reason,
                            "cg_iters": cg_iters,
                            "cg_residual": cg_residual,
                            "direction_norm": float(lin_diag["direction_norm"]),
                            "direction_over_r": float(lin_diag["direction_norm"]) / max(float(rk), 1e-300),
                            "linear_residual_abs": linear_residual_abs,
                            "linear_forcing_bound": linear_forcing_bound,
                            "linear_forcing_ratio": linear_forcing_ratio,
                            "linear_forcing_effective_bound": linear_forcing_effective_bound,
                            "linear_forcing_effective_ratio": linear_forcing_effective_ratio,
                            "regularized_linear_residual_abs_exact": float(lin_diag["regularized_linear_residual_abs_exact"]),
                            "regularized_linear_residual_over_r2_exact": float(lin_diag["regularized_linear_residual_abs_exact"]) / max(float(rk) * float(rk), 1e-300),
                            "unregularized_linear_residual_abs": float(lin_diag["unregularized_linear_residual_abs"]),
                            "unregularized_linear_residual_over_r2": float(lin_diag["unregularized_linear_residual_abs"]) / max(float(rk) * float(rk), 1e-300),
                            "mu_direction_norm": float(lin_diag["mu_direction_norm"]),
                            "mu_direction_norm_over_r2": float(lin_diag["mu_direction_norm"]) / max(float(rk) * float(rk), 1e-300),
                            "mu_over_r": float(direction.mu) / max(float(rk), 1e-300),
                            "forcing_floor_active": forcing_floor_active,
                            "hvp_calls": hvp_calls,
                            "projection_calls": int(full_trial["projection_calls"]),
                            "num_active_blocks": int(full_trial["num_active_blocks"]),
                            "pava_min_block_size": int(full_trial["pava_min_block_size"]),
                            "pava_max_block_size": int(full_trial["pava_max_block_size"]),
                            "num_active_cumulative_constraints": int(full_trial["num_active_cumulative_constraints"]),
                            "min_sorted_u_gap": float(full_trial["min_sorted_u_gap"]),
                        }
                    )
                full_trial_residual_norm = float(full_trial["residual_norm"])
                residual_test_passed = bool(residual_pass)

                if method == "hybrid_no_restoration":
                    lam_feas = feasibility_violations(np.asarray(full_trial["lam"]), problem.sigma)["max"]
                    if direction.spd_probe_min <= 1e-12 or lam_feas > 1e-6:
                        full_accepted = False
                        reject_reason = "spd_or_feasibility"

                if full_accepted and method in FULL_STEP_METHODS:
                    event = "SSN_FULL"
                    line_j = 0
                    alpha = 1.0
                    trial_for_row = full_trial
                    w = np.asarray(full_trial["w"])
                    lam = np.asarray(full_trial["lam"])
                    accepted_candidate = True
                    break
                elif full_accepted and method in LINE_SEARCH_METHODS | {"hybrid_no_restoration"}:
                    event = "LS_FIRST" if method != "hybrid_no_restoration" else "SSN_FULL"
                    line_j = 0
                    alpha = 1.0
                    trial_for_row = full_trial
                    w = np.asarray(full_trial["w"])
                    lam = np.asarray(full_trial["lam"])
                    accepted_candidate = True
                    break
                elif method in LINE_SEARCH_METHODS:
                    accepted = False
                    profile_rows: list[dict[str, object]] = []
                    seen_profile_alphas: set[float] = set()
                    accepted_alpha: float | None = None

                    def append_profile_row(a: float, line_index: int | str, trial: dict[str, object], *, actual_trial: bool) -> None:
                        trial_compat_pass = True
                        if method != "hybrid_line_residual_only":
                            trial_compat_pass = float(trial["compat_effective_ratio"]) <= 1.0
                        trial_residual_pass = _line_residual_pass(
                            method,
                            float(trial["residual_norm"]),
                            float(rk),
                            float(a),
                            active_params,
                        )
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

                    for j in range(0, active_params.m_ls + 1):
                        a = active_params.gamma**j
                        trial = _trial(problem, w, lam, direction, rk, a, active_params, restore=True)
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
                            residual_test_passed = True
                            break
                    diagnostic_alphas = [1.0, 0.8] + [0.5**j for j in range(1, active_params.m_ls + 1)]
                    for j in range(0, active_params.m_ls + 1):
                        diagnostic_alphas.append(active_params.gamma**j)
                    for a in sorted({round(float(value), 15) for value in diagnostic_alphas if value > 0}, reverse=True):
                        if a in seen_profile_alphas:
                            continue
                        trial = _trial(problem, w if accepted else previous_w, lam if accepted else previous_lam, direction, rk, a, active_params, restore=True)
                        if accepted:
                            # The algorithm state has moved after acceptance; recompute diagnostics from z_k.
                            trial = _trial(problem, previous_w, previous_lam, direction, rk, a, active_params, restore=True)
                        append_profile_row(a, "diagnostic", trial, actual_trial=False)
                        if accepted_alpha is not None and abs(a - accepted_alpha) <= 1e-14:
                            profile_rows[-1]["accepted"] = True
                    profile_rows.sort(key=lambda row: float(row["alpha"]), reverse=True)
                    if profile_rows and output_dir is not None and profiles_written < active_params.profile_limit_per_run:
                        if any(bool(row["accepted"]) and int(row["line_search_j"]) > 0 for row in profile_rows) or profiles_written == 0:
                            profile_dir = output_dir / "results" / "raw" / "line_profiles"
                            name = f"{problem.problem_id}_{method}_{candidate_name}_k{k}.csv".replace("/", "_")
                            _write_csv_union(profile_dir / name, profile_rows)
                            profiles_written += 1
                    if accepted:
                        break

            if not accepted_candidate and method == "ssn_always_full":
                if not theta_updated and invalid_direction_seen:
                    rho_k = math.nan
                    theta_next, theta_event = update_theta(theta_current, math.nan, active_params)
                    if active_params.use_ssn0516_mu:
                        kappa_mu_next, kappa_mu_event = update_ssn0516_kappa(kappa_mu_current, math.nan, active_params)
                    theta_updated = True
                event = "FAIL"
                reject_reason = reject_reason or "no_valid_direction"
            elif not accepted_candidate:
                if not theta_updated and invalid_direction_seen:
                    rho_k = math.nan
                    theta_next, theta_event = update_theta(theta_current, math.nan, active_params)
                    if active_params.use_ssn0516_mu:
                        kappa_mu_next, kappa_mu_event = update_ssn0516_kappa(kappa_mu_current, math.nan, active_params)
                    theta_updated = True
                if method in PPA_METHODS:
                    ppa_index = ppa_fallback_count if active_params.ppa_mu_use_fallback_count or method in BLOCK_PPA_METHODS else k
                    if method in CAPR_METHODS:
                        capr = capr_repair_step(
                            problem,
                            w,
                            lam,
                            ppa_index,
                            active_params,
                            float(rk),
                            direct_only=(method == "hybrid_capr_direct"),
                        )
                        ppa = capr.ppa
                        if ppa is not None:
                            ppa_stats = {
                                "ppa_mu": ppa.mu,
                                "ppa_mu_lambda": ppa.mu_lambda,
                                "ppa_alpha": ppa.alpha,
                                "ppa_residual": ppa.ppa_residual,
                                "ppa_target": ppa.target,
                                "ppa_target_summable": ppa.target_summable,
                                "ppa_envelope_bound": ppa.envelope_bound,
                                "ppa_envelope_passed": ppa.envelope_passed,
                                "ppa_envelope_xi": ppa.envelope_xi,
                                "ppa_envelope_eps": ppa.envelope_eps,
                                "ppa_residual_scaled": ppa.ppa_residual * ppa.mu * ppa.mu,
                                "ppa_inner_iters": ppa.inner_iters,
                                "ppa_cg_iters_total": ppa.cg_iters_total,
                                "ppa_line_search_backtracks": ppa.line_search_backtracks,
                                "ppa_status": ppa.status,
                                "ppa_mode": ppa.mode,
                                "accepted_ppa_tolerance": ppa.accepted,
                                "ppa_retry_attempts": capr.retry + 1,
                                "ppa_retry_status": "accepted" if capr.accepted else "exhausted",
                                "ppa_retry_final_reject_reason": "" if capr.accepted else capr.status,
                                "projection_calls": ppa.projection_calls,
                            }
                        capr_stats = {
                            "capr_event": capr.event_type,
                            "capr_retry": capr.retry,
                            "capr_sigma": capr.sigma,
                            "capr_model_status": capr.model_status,
                            "capr_model_iters": capr.model_iters,
                            "capr_model_grad_norm": capr.model_grad_norm,
                            "capr_candidate_count": capr.candidate_count,
                            "capr_actual_G_norm": ppa.ppa_residual if ppa is not None else "",
                            "capr_actual_G_over_eta": (ppa.ppa_residual / max(ppa.target, 1e-300)) if ppa is not None else "",
                            "capr_mismatch_norm": capr.mismatch_norm,
                            "capr_cert_bound": capr.cert_bound,
                            "capr_cert_bound_over_eta": (capr.cert_bound / max(ppa.target, 1e-300)) if ppa is not None and math.isfinite(float(capr.cert_bound)) else "",
                            "capr_actual_psi": capr.best_actual_psi,
                            "capr_direct_accepted": capr.direct_accepted,
                            "capr_warm_start_used": capr.warm_start_used,
                            "capr_status": capr.status,
                        }
                        projection_calls += int(capr.projection_calls)
                        if capr.accepted and ppa is not None:
                            w = np.asarray(ppa.w, dtype=float)
                            lam = np.asarray(ppa.lam, dtype=float)
                            event = capr.event_type
                        else:
                            event = "FAIL"
                            reject_reason = capr.status or "capr_failed_certificate"
                    else:
                        retry_max = max(1, int(active_params.ppa_retry_max_attempts))
                        retry_enabled = retry_max > 1
                        fixed_target = None
                        if active_params.ppa_retry_fixed_target:
                            base_mu = ppa_mu(ppa_index, active_params)
                            fixed_target = ppa_target_practical(base_mu, float(rk), active_params, ppa_index)
                        ppa: PPAResult | None = None
                        ppa_accepted = False
                        ppa_projection_calls_total = 0
                        ppa_inner_iters_total = 0
                        ppa_cg_iters_total = 0
                        ppa_backtracks_total = 0
                        retry_attempts_used = 0
                        ppa_reject_reason = ""
                        for retry_attempt in range(retry_max):
                            retry_attempts_used = retry_attempt + 1
                            attempt_params = ppa_retry_attempt_params(active_params, ppa_index, retry_attempt) if retry_enabled else active_params
                            attempt_target = fixed_target if fixed_target is not None else None
                            if method in {"hybrid_ppa_inner", "hybrid_ppa_block_inner"}:
                                attempt_ppa = ppa_fallback_inner(problem, w, lam, ppa_index, attempt_params, float(rk), target_override=attempt_target)
                            else:
                                attempt_ppa = ppa_fallback_one_shot(problem, w, lam, ppa_index, attempt_params, float(rk), target_override=attempt_target)
                                if attempt_params.ppa_escalate_to_inner and not attempt_ppa.accepted:
                                    attempt_ppa = ppa_fallback_inner(problem, w, lam, ppa_index, attempt_params, float(rk), target_override=attempt_target)
                            attempt_projection_calls = int(attempt_ppa.projection_calls)
                            attempt_inner_iters = int(attempt_ppa.inner_iters)
                            attempt_cg_iters = int(attempt_ppa.cg_iters_total)
                            attempt_backtracks = int(attempt_ppa.line_search_backtracks)
                            if active_params.ppa_retry_robust_phase and not attempt_ppa.accepted:
                                robust_ppa = ppa_fallback_lbfgs(
                                    problem,
                                    w,
                                    lam,
                                    ppa_index,
                                    attempt_params,
                                    float(rk),
                                    target_override=attempt_target,
                                    initial_w=attempt_ppa.w,
                                )
                                attempt_projection_calls += int(robust_ppa.projection_calls)
                                attempt_inner_iters += int(robust_ppa.inner_iters)
                                attempt_cg_iters += int(robust_ppa.cg_iters_total)
                                attempt_backtracks += int(robust_ppa.line_search_backtracks)
                                attempt_ppa = robust_ppa
                            envelope_bound, _, envelope_xi, envelope_eps = ppa_residual_envelope(residual_history, k, active_params)
                            envelope_passed = bool(float(attempt_ppa.residual_norm) <= envelope_bound)
                            attempt_ppa.envelope_bound = envelope_bound
                            attempt_ppa.envelope_passed = envelope_passed
                            attempt_ppa.envelope_xi = envelope_xi
                            attempt_ppa.envelope_eps = envelope_eps
                            ppa_projection_calls_total += attempt_projection_calls
                            ppa_inner_iters_total += attempt_inner_iters
                            ppa_cg_iters_total += attempt_cg_iters
                            ppa_backtracks_total += attempt_backtracks
                            ppa = attempt_ppa
                            certificate_ok = (not active_params.ppa_reject_failed_certificate) or bool(ppa.accepted)
                            if certificate_ok and envelope_passed:
                                ppa_accepted = True
                                ppa_reject_reason = ""
                                break
                            ppa_reject_reason = "ppa_certificate_failed" if not certificate_ok else "ppa_residual_envelope_failed"
                            if deadline is not None and perf_counter() >= deadline:
                                ppa_reject_reason = "ppa_retry_time_limit"
                                break
                        if ppa is None:
                            event = "FAIL"
                            reject_reason = "ppa_retry_no_attempt"
                        else:
                            ppa_stats = {
                                "ppa_mu": ppa.mu,
                                "ppa_mu_lambda": ppa.mu_lambda,
                                "ppa_alpha": ppa.alpha,
                                "ppa_residual": ppa.ppa_residual,
                                "ppa_target": ppa.target,
                                "ppa_target_summable": ppa.target_summable,
                                "ppa_envelope_bound": ppa.envelope_bound,
                                "ppa_envelope_passed": ppa.envelope_passed,
                                "ppa_envelope_xi": ppa.envelope_xi,
                                "ppa_envelope_eps": ppa.envelope_eps,
                                "ppa_residual_scaled": ppa.ppa_residual * ppa.mu * ppa.mu,
                                "ppa_inner_iters": ppa_inner_iters_total,
                                "ppa_cg_iters_total": ppa_cg_iters_total,
                                "ppa_line_search_backtracks": ppa_backtracks_total,
                                "ppa_status": ppa.status,
                                "ppa_mode": ppa.mode,
                                "accepted_ppa_tolerance": ppa.accepted,
                                "ppa_retry_attempts": retry_attempts_used,
                                "ppa_retry_status": "accepted" if ppa_accepted else "exhausted",
                                "ppa_retry_final_reject_reason": ppa_reject_reason,
                                "projection_calls": ppa_projection_calls_total,
                            }
                            projection_calls += int(ppa_projection_calls_total)
                            if ppa_accepted:
                                w = np.asarray(ppa.w, dtype=float)
                                lam = np.asarray(ppa.lam, dtype=float)
                                event = "PPA_FALLBACK"
                            elif retry_enabled and not active_params.ppa_retry_exhausted_to_eg:
                                event = "FAIL"
                                reject_reason = ppa_reject_reason or "ppa_retry_exhausted"
                            else:
                                reject_reason = ppa_reject_reason or "ppa_certificate_failed"
                                w, lam, eg_stats = eg_fallback(problem, w, lam, rk, active_params, deadline)
                                projection_calls += int(eg_stats["projection_calls"])
                                event = "EG_FALLBACK"
                                if strict_eg_active:
                                    strict_eg_remaining = max(0, strict_eg_remaining - 1)
                    ppa_fallback_count += 1
                else:
                    w, lam, eg_stats = eg_fallback(problem, w, lam, rk, active_params, deadline)
                    projection_calls += int(eg_stats["projection_calls"])
                    event = "EG_FALLBACK"
                    if strict_eg_active:
                        strict_eg_remaining = max(0, strict_eg_remaining - 1)
            if theta_updated:
                theta_k = float(theta_next)
                if active_params.use_ssn0516_mu:
                    kappa_mu_k = float(kappa_mu_next)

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
            raw_trial_residual_norm = float(trial_for_row["raw_trial_residual_norm"])
            restored_trial_residual_norm = float(trial_for_row["restored_trial_residual_norm"])
            restoration_correction_norm = float(trial_for_row["restoration_correction_norm"])
            num_active_blocks = int(trial_for_row["num_active_blocks"])
            pava_min_block_size = int(trial_for_row["pava_min_block_size"])
            pava_max_block_size = int(trial_for_row["pava_max_block_size"])
            num_active_cumulative_constraints = int(trial_for_row["num_active_cumulative_constraints"])
            sorted_gap = float(trial_for_row["min_sorted_u_gap"])
        else:
            geom = problem.geometry(w, lam)
            num_active_blocks = int(geom["num_active_blocks"])
            sorted_gap = float(geom["min_sorted_u_gap"])
            raw_trial_residual_norm = ""
            restored_trial_residual_norm = ""
            restoration_correction_norm = ""
            pava_min_block_size = ""
            pava_max_block_size = ""
            num_active_cumulative_constraints = ""
        projection_calls_total += int(projection_calls)
        candidate_tests_total += int(candidate_tests)
        best_residual = min(best_residual, float(r_next))
        state_diag = _state_diagnostics(problem, w, lam, active_params)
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
                "residual_test_passed": residual_test_passed,
                "residual_ratio_trial": residual_ratio,
                "full_trial_residual_norm": full_trial_residual_norm,
                "raw_trial_residual_norm": raw_trial_residual_norm,
                "restored_trial_residual_norm": restored_trial_residual_norm,
                "residual_ratio_after_step": float(r_next) / max(float(rk), 1e-300),
                "best_residual_so_far": best_residual,
                "eg_inner_iters": int(eg_stats["eg_inner_iters"]),
                "eg_backtracks": int(eg_stats["eg_backtracks"]),
                "eg_fallback_status": eg_stats.get("eg_fallback_status", ""),
                "eg_target_residual": eg_stats.get("eg_target_residual", ""),
                "eg_final_ratio": eg_stats.get("eg_final_ratio", ""),
                "eg_target_met": eg_stats.get("eg_target_met", ""),
                "ppa_mu": ppa_stats.get("ppa_mu", ""),
                "ppa_mu_lambda": ppa_stats.get("ppa_mu_lambda", ""),
                "ppa_alpha": ppa_stats.get("ppa_alpha", ""),
                "ppa_residual": ppa_stats.get("ppa_residual", ""),
                "ppa_target": ppa_stats.get("ppa_target", ""),
                "ppa_target_summable": ppa_stats.get("ppa_target_summable", ""),
                "ppa_envelope_bound": ppa_stats.get("ppa_envelope_bound", ""),
                "ppa_envelope_passed": ppa_stats.get("ppa_envelope_passed", ""),
                "ppa_envelope_xi": ppa_stats.get("ppa_envelope_xi", ""),
                "ppa_envelope_eps": ppa_stats.get("ppa_envelope_eps", ""),
                "ppa_residual_scaled": ppa_stats.get("ppa_residual_scaled", ""),
                "ppa_inner_iters": ppa_stats.get("ppa_inner_iters", 0),
                "ppa_cg_iters_total": ppa_stats.get("ppa_cg_iters_total", 0),
                "ppa_line_search_backtracks": ppa_stats.get("ppa_line_search_backtracks", 0),
                "ppa_status": ppa_stats.get("ppa_status", ""),
                "ppa_mode": ppa_stats.get("ppa_mode", ""),
                "accepted_ppa_tolerance": ppa_stats.get("accepted_ppa_tolerance", ""),
                "ppa_retry_attempts": ppa_stats.get("ppa_retry_attempts", 0),
                "ppa_retry_status": ppa_stats.get("ppa_retry_status", ""),
                "ppa_retry_final_reject_reason": ppa_stats.get("ppa_retry_final_reject_reason", ""),
                "capr_event": capr_stats.get("capr_event", ""),
                "capr_retry": capr_stats.get("capr_retry", ""),
                "capr_sigma": capr_stats.get("capr_sigma", ""),
                "capr_model_status": capr_stats.get("capr_model_status", ""),
                "capr_model_iters": capr_stats.get("capr_model_iters", 0),
                "capr_model_grad_norm": capr_stats.get("capr_model_grad_norm", ""),
                "capr_candidate_count": capr_stats.get("capr_candidate_count", 0),
                "capr_actual_G_norm": capr_stats.get("capr_actual_G_norm", ""),
                "capr_actual_G_over_eta": capr_stats.get("capr_actual_G_over_eta", ""),
                "capr_mismatch_norm": capr_stats.get("capr_mismatch_norm", ""),
                "capr_cert_bound": capr_stats.get("capr_cert_bound", ""),
                "capr_cert_bound_over_eta": capr_stats.get("capr_cert_bound_over_eta", ""),
                "capr_actual_psi": capr_stats.get("capr_actual_psi", ""),
                "capr_direct_accepted": capr_stats.get("capr_direct_accepted", ""),
                "capr_warm_start_used": capr_stats.get("capr_warm_start_used", ""),
                "capr_status": capr_stats.get("capr_status", ""),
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
                "projection_calls_total": projection_calls_total,
                "candidate_tests": candidate_tests,
                "candidate_tests_total": candidate_tests_total,
                "num_active_blocks": num_active_blocks,
                "pava_num_blocks": state_diag["pava_num_blocks"],
                "pava_min_block_size": pava_min_block_size if pava_min_block_size != "" else state_diag["pava_min_block_size"],
                "pava_max_block_size": pava_max_block_size if pava_max_block_size != "" else state_diag["pava_max_block_size"],
                "num_active_cumulative_constraints": num_active_cumulative_constraints if num_active_cumulative_constraints != "" else state_diag["num_active_cumulative_constraints"],
                "min_sorted_u_gap": sorted_gap,
                "loss_sorted_min_gap": state_diag["loss_sorted_min_gap"],
                "loss_sorted_cutoff_gap": state_diag["loss_sorted_cutoff_gap"],
                "normal_cell_margin_proxy": state_diag["normal_cell_margin_proxy"],
                "step_norm_w": float(np.linalg.norm(w - previous_w)),
                "step_norm_lambda": float(np.linalg.norm(lam - previous_lam)),
                "newton_direction_norm": float(math.hypot(float(np.linalg.norm(w - previous_w)), float(np.linalg.norm(lam - previous_lam)))),
                "restoration_correction_norm": restoration_correction_norm,
                "lambda_feasibility_violation": state_diag["lambda_feasibility_violation"],
                "lambda_min": state_diag["lambda_min"],
                "lambda_max": state_diag["lambda_max"],
                "lambda_sum": state_diag["lambda_sum"],
                "residual_block1_norm": state_diag["residual_block1_norm"],
                "residual_block2_norm": state_diag["residual_block2_norm"],
                "termination_reason": "",
                "spd_probe_min": spd_probe_min,
                "candidate_piece": candidate_piece,
                "theta_k": theta_current,
                "mu_k": mu_k,
                "rho_k": rho_k,
                "theta_next": theta_next,
                "theta_event": theta_event,
                "use_adaptive_theta": active_params.use_adaptive_theta,
                "use_ssn0516_mu": active_params.use_ssn0516_mu,
                "mu_strategy": _mu_strategy(active_params),
                "kappa_mu_k": kappa_mu_current,
                "kappa_mu_next": kappa_mu_next,
                "kappa_mu_event": kappa_mu_event,
                "stagnation_detected": bool(stagnation["detected"]),
                "stagnation_trigger_reason": stagnation_trigger_reason,
                "stagnation_trigger_count": stagnation_trigger_count,
                "stagnation_window_ratio": stagnation["window_ratio"],
                "stagnation_damped_fraction": stagnation["damped_fraction"],
                "stagnation_compat_window_max": stagnation["compat_window_max"],
                "stagnation_eg_override": force_eg_override,
                "precision_switch": precision_switch_this_iter,
                "current_cg_rtol": current_cg_rtol,
                "current_projector_tol": current_projector_tol,
                "active_rho_E": active_rho_E,
                "strict_eg_active": strict_eg_active,
            }
        )
        rows.append(row)
        if event != "FAIL" and math.isfinite(float(r_next)):
            event_history.append(event)
            residual_history.append(float(r_next))
            compat_history.append(float(compat_ratio) if compat_ratio != "" else math.nan)
        if event == "FAIL" or not math.isfinite(r_next):
            stopped = True
            break
    if not stopped:
        rk = problem.residual_norm(w, lam)
        row = _base_row(problem, method, max_outer, "FAIL", rk, problem.objective(w), 0.0, cumulative, params)
        row.update(_empty_step_fields(params, theta_k=theta_k, theta_next=theta_k, kappa_mu_k=kappa_mu_k, kappa_mu_next=kappa_mu_k))
        row.update(_state_diagnostics(problem, w, lam, replace(params, projector_tol=current_projector_tol)))
        best_residual = min(best_residual, float(rk))
        row["best_residual_so_far"] = best_residual
        row["projection_calls_total"] = projection_calls_total
        row["candidate_tests_total"] = candidate_tests_total
        row["current_cg_rtol"] = current_cg_rtol
        row["current_projector_tol"] = current_projector_tol
        row["stagnation_trigger_count"] = stagnation_trigger_count
        row["termination_reason"] = "max_outer"
        rows.append(row)
    if final_state is not None:
        final_state["w"] = np.asarray(w, dtype=float).copy()
        final_state["lam"] = np.asarray(lam, dtype=float).copy()
    if output_dir is not None and params.write_trial_log and trial_log_rows:
        _write_csv_union(output_dir / "results" / "raw" / "ssn_trial_log.csv", trial_log_rows)
    return rows


def allowed_trace_events(rows: list[dict[str, object]]) -> bool:
    active = [row for row in rows if row.get("event_type") not in {"INIT", "STOP"}]
    return all(str(row.get("event_type")) in ACCEPTED_EVENTS for row in active)
