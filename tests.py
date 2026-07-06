"""Correctness checks for the experiment bundle."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .algorithms import (
    AlgorithmParams,
    all_candidate_projectors,
    allowed_trace_events,
    capr_repair_step,
    compatibility_threshold,
    compute_direction,
    eg_inner_limit,
    eg_target_reached,
    initial_theta,
    ppa_fallback_inner,
    ppa_fallback_one_shot,
    ppa_hessian_matvec,
    ppa_objective,
    ppa_reduced_gradient,
    regularization_mu,
    run_method,
    update_theta,
)
from .losses import LogisticLoss, SquaredLoss, make_logistic_loss, make_squared_loss
from .projection import (
    active_prefix_cuts,
    apply_hs_jacobian,
    build_hs_jacobian,
    cuts_from_blocks,
    dense_sorted_qp_projection,
    feasibility_violations,
    local_cell_residual,
    multiplier_support_cuts,
    project_permutahedron,
)
from .spectral import SpectralProblem, make_spectrum


class _StaticProjectionProblem:
    def __init__(self, sigma: np.ndarray, u: np.ndarray):
        self.sigma = np.asarray(sigma, dtype=float)
        self._u = np.asarray(u, dtype=float)
        self.n = int(self.sigma.size)

    def losses(self, w: np.ndarray) -> np.ndarray:
        _ = w
        return self._u.copy()

    def project_lambda(self, y: np.ndarray):
        return project_permutahedron(y, self.sigma)


def _record(name: str, passed: bool, metric: float | str = "", detail: str = "") -> dict[str, object]:
    return {"test": name, "passed": bool(passed), "metric": metric, "detail": detail}


def projection_tests(rng: np.random.Generator) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    max_ref_err = 0.0
    max_feas = 0.0
    for n in [5, 10]:
        sigma = make_spectrum("exp_decay", n, 5.0)
        for _ in range(3):
            y = rng.normal(size=n)
            proj = project_permutahedron(y, sigma)
            ref = dense_sorted_qp_projection(y, sigma)
            max_ref_err = max(max_ref_err, float(np.linalg.norm(proj.value - ref)))
            max_feas = max(max_feas, feasibility_violations(proj.value, sigma)["max"])
            y2 = rng.normal(size=n)
            p2 = project_permutahedron(y2, sigma).value
            lhs = np.linalg.norm(proj.value - p2)
            rhs = np.linalg.norm(y - y2) + 1e-12
            rows.append(_record("projection_nonexpansive", lhs <= rhs + 1e-9, lhs / rhs))
    rows.append(_record("projection_reference_slsqp", max_ref_err < 2e-7, max_ref_err))
    rows.append(_record("projection_feasibility", max_feas < 2e-9, max_feas))
    return rows


def hs_jacobian_tests(rng: np.random.Generator) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    sigma = make_spectrum("piecewise", 12)
    errs = []
    for _ in range(8):
        y = np.linspace(-2, 2, 12) + 0.05 * rng.normal(size=12)
        h = rng.normal(size=12)
        h /= max(np.linalg.norm(h), 1e-12)
        err = local_cell_residual(y, 1e-8 * h, sigma)
        errs.append(err)
        proj = project_permutahedron(y, sigma)
        dense = build_hs_jacobian(proj) @ h
        applied = apply_hs_jacobian(h, proj)
        rows.append(_record("hs_jacobian_apply_dense", np.linalg.norm(dense - applied) < 1e-10, np.linalg.norm(dense - applied)))
    rows.append(_record("hs_jacobian_local_model", max(errs) < 1e-6, max(errs)))
    return rows


def hs_candidate_projector_tests() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    sigma = np.array([0.5, 0.3, 0.2])
    w = np.zeros(1)
    lam = np.zeros(3)

    free_problem = _StaticProjectionProblem(sigma, np.array([0.2, 0.3, 0.5]))
    free_base = free_problem.project_lambda(free_problem.losses(w))
    free_candidates = all_candidate_projectors(free_problem, w, lam, tol=1e-10)
    free_blocks = [projector.blocks for _, projector in free_candidates]
    expected_blocks = {
        ((0, 3),),
        ((0, 1), (1, 3)),
        ((0, 2), (2, 3)),
        ((0, 1), (1, 2), (2, 3)),
    }
    rows.append(
        _record(
            "hs_candidate_enumerates_free_active_cuts",
            set(free_blocks) == expected_blocks,
            len(free_blocks),
        )
    )
    rows.append(_record("hs_candidate_unique_blocks", len(free_blocks) == len(set(free_blocks)), len(free_blocks)))
    rows.append(_record("hs_candidate_includes_pava_cell", free_base.blocks in set(free_blocks), str(free_base.blocks)))

    active = set(active_prefix_cuts(free_base, tol=1e-10))
    support = set(multiplier_support_cuts(free_base, tuple(sorted(active)), tol=1e-10))
    subset_ok = all(support <= set(cuts_from_blocks(blocks, free_problem.n)) <= active for blocks in free_blocks)
    rows.append(_record("hs_candidate_support_subset_K_subset_active", subset_ok, f"{len(support)}/{len(active)}"))

    constrained_problem = _StaticProjectionProblem(sigma, np.array([0.0, 0.0, 1.0]))
    constrained_candidates = all_candidate_projectors(constrained_problem, w, lam, tol=1e-10)
    constrained_blocks = [projector.blocks for _, projector in constrained_candidates]
    rows.append(
        _record(
            "hs_candidate_excludes_illegal_heuristic_cells",
            constrained_blocks == [((0, 2), (2, 3))],
            str(constrained_blocks),
        )
    )
    return rows


def loss_tests(rng: np.random.Generator) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for loss_name, maker in [("squared", make_squared_loss), ("logistic", make_logistic_loss)]:
        loss, _ = maker(30, 5, int(rng.integers(1000)), reg=1e-4)
        w = rng.normal(size=loss.d)
        v = rng.normal(size=loss.d)
        lam = np.ones(loss.n) / loss.n
        eps = 1e-6
        grad = loss.weighted_grad(w, lam)
        obj_plus = float(lam @ loss.losses(w + eps * v) + loss.ridge_value(w + eps * v))
        obj_minus = float(lam @ loss.losses(w - eps * v) + loss.ridge_value(w - eps * v))
        fd = (obj_plus - obj_minus) / (2 * eps)
        rows.append(_record(f"{loss_name}_gradient_fd", abs(fd - grad @ v) < 2e-5, abs(fd - grad @ v)))
        hv = loss.hessian_weighted_matvec(w, lam, v)
        gp = loss.weighted_grad(w + eps * v, lam)
        gm = loss.weighted_grad(w - eps * v, lam)
        fd_hv = (gp - gm) / (2 * eps)
        rows.append(_record(f"{loss_name}_hvp_fd", np.linalg.norm(fd_hv - hv) < 2e-5, np.linalg.norm(fd_hv - hv)))
    return rows


def ridge_convention_tests(rng: np.random.Generator) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for loss_name, maker in [("squared", make_squared_loss), ("logistic", make_logistic_loss)]:
        loss, _ = maker(40, 6, int(rng.integers(1000)), reg=1e-4)
        sigma = make_spectrum("topk", loss.n, 0.2)
        problem = SpectralProblem(f"{loss_name}_ridge_convention", loss, sigma, 123)
        w = rng.normal(size=loss.d) * 0.2
        lam = problem.restored_lambda(w, sigma.copy()).value
        base = loss.losses(w)
        ridge = loss.ridge_value(w)
        split_losses = base + ridge
        explicit_obj = problem.objective(w)
        split_obj = float(sigma @ np.sort(split_losses)[::-1])
        rows.append(
            _record(
                f"{loss_name}_explicit_ridge_objective_matches_split",
                abs(explicit_obj - split_obj) <= 1e-12 * max(1.0, abs(split_obj)),
                abs(explicit_obj - split_obj),
            )
        )
        r1, r2, _ = problem.residual_parts(w, lam)
        split_grad_matrix = loss.grad_matrix(w) + loss.ridge_grad(w)[None, :]
        split_r1 = split_grad_matrix.T @ lam
        split_r2 = lam - problem.project_lambda(lam + split_losses).value
        rows.append(
            _record(
                f"{loss_name}_explicit_ridge_r1_matches_split",
                np.linalg.norm(r1 - split_r1) <= 1e-12,
                np.linalg.norm(r1 - split_r1),
            )
        )
        rows.append(
            _record(
                f"{loss_name}_explicit_ridge_r2_matches_split",
                np.linalg.norm(r2 - split_r2) <= 1e-12,
                np.linalg.norm(r2 - split_r2),
            )
        )
    return rows


def residual_schur_tests(rng: np.random.Generator) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    loss, _ = make_squared_loss(40, 6, 123, kappa=10.0, tau_tie=1e-6, reg=1e-5)
    problem = SpectralProblem("test_problem", loss, make_spectrum("topk", loss.n, 0.1), 123)
    w = rng.normal(size=problem.d) * 0.1
    lam = problem.sigma.copy()
    residual = problem.residual(w, lam)
    rows.append(_record("residual_dimension", residual.size == problem.n + problem.d, residual.size))
    rk = problem.residual_norm(w, lam)
    direction = compute_direction(problem, w, lam, rk, AlgorithmParams(cg_rtol=1e-10, cg_atol=1e-12))
    rows.append(_record("schur_cg_converged", direction.cg_residual < 1e-7, direction.cg_residual))
    rows.append(
        _record(
            "schur_effective_forcing_condition",
            direction.linear_forcing_effective_ratio <= 1.0 + 1e-10,
            direction.linear_forcing_effective_ratio,
        )
    )
    rows.append(
        _record(
            "schur_default_forcing_floor_1e12",
            abs(direction.linear_forcing_effective_bound - max(direction.linear_forcing_bound, 1e-12)) <= 1e-24
            and direction.forcing_floor_active == (1e-12 > direction.linear_forcing_bound)
            and direction.linear_forcing_effective_ratio <= direction.linear_forcing_ratio + 1e-15,
            direction.linear_forcing_effective_bound,
        )
    )
    no_floor_direction = compute_direction(
        problem,
        w,
        lam,
        rk,
        AlgorithmParams(cg_rtol=1e-10, cg_atol=1e-12, forcing_abs_floor=0.0),
    )
    rows.append(
        _record(
            "schur_zero_floor_recovers_theory_bound",
            not no_floor_direction.forcing_floor_active
            and abs(no_floor_direction.linear_forcing_effective_bound - no_floor_direction.linear_forcing_bound) <= 1e-24
            and abs(no_floor_direction.linear_forcing_effective_ratio - no_floor_direction.linear_forcing_ratio) <= 1e-12,
            no_floor_direction.linear_forcing_effective_bound,
        )
    )
    rows.append(_record("schur_spd_probe", direction.spd_probe_min > 0.0, direction.spd_probe_min))
    return rows


def theta_tests() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    params = AlgorithmParams(
        theta0=1.0,
        theta_min=1e-3,
        theta_max=1e3,
        alpha1=1e-4,
        alpha2=1e-2,
        beta0=0.5,
        beta1=2.0,
        beta2=10.0,
        use_ssn0516_mu=False,
    )
    theta, event = update_theta(1.0, params.alpha2, params)
    rows.append(_record("theta_update_decrease", abs(theta - 0.5) < 1e-15 and event == "THETA_DECREASE", theta))
    theta, event = update_theta(1.0, params.alpha1, params)
    rows.append(_record("theta_update_mild", abs(theta - 2.0) < 1e-15 and event == "THETA_INCREASE_MILD", theta))
    theta, event = update_theta(1.0, params.alpha1 / 10.0, params)
    rows.append(_record("theta_update_strong", abs(theta - 10.0) < 1e-15 and event == "THETA_INCREASE_STRONG", theta))
    theta_low, _ = update_theta(params.theta_min, params.alpha2, params)
    theta_high, _ = update_theta(params.theta_max, -math.inf, params)
    rows.append(_record("theta_bounds", params.theta_min <= theta_low <= params.theta_max and params.theta_min <= theta_high <= params.theta_max, f"{theta_low},{theta_high}"))
    rows.append(_record("theta_fixed_mu_fallback", update_theta(2.0, 1.0, AlgorithmParams(use_adaptive_theta=False))[1] == "THETA_UNCHANGED", ""))
    rows.append(_record("mu_scaling_adaptive", abs(regularization_mu(3.0, 2.0, params) - 6.0) < 1e-15, regularization_mu(3.0, 2.0, params)))
    fixed_params = AlgorithmParams(use_adaptive_theta=False, mu_scale=10.0, mu_min=1e-16, use_ssn0516_mu=False)
    rows.append(_record("mu_scaling_fixed", abs(regularization_mu(3.0, 2.0, fixed_params) - 30.0) < 1e-15, regularization_mu(3.0, 2.0, fixed_params)))
    tiny_mu = regularization_mu(1e-20, 1.0, AlgorithmParams(mu_min=1e-16, use_ssn0516_mu=False))
    rows.append(_record("mu_floor", tiny_mu == 1e-16, tiny_mu))
    return rows


def diagnostic_field_tests() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    params = AlgorithmParams(c_pi=2.0, compat_abs_tol=1e-12, max_inner=0)
    threshold = compatibility_threshold(1e-8, params)
    rows.append(_record("compat_threshold_includes_abs_tol", abs(threshold - (2e-16 + 1e-12)) < 1e-24, threshold))
    rows.append(_record("eg_inner_limit_unbounded_zero", eg_inner_limit(params) is None, ""))
    rows.append(_record("eg_inner_limit_unbounded_none", eg_inner_limit(AlgorithmParams(max_inner=None)) is None, ""))
    rows.append(_record("eg_target_reached_with_slack", eg_target_reached(1.0 + 5e-15, 1.0, AlgorithmParams(eg_target_atol=1e-14, eg_target_rtol=0.0)), ""))
    return rows


def ppa_gradient_tests(rng: np.random.Generator) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    loss, _ = make_squared_loss(48, 6, 918, kappa=8.0, tau_tie=1e-3, reg=1e-4)
    problem = SpectralProblem("ppa_gradient_test", loss, make_spectrum("exp_decay", loss.n, 4.0), 918)
    w_old = 0.1 * rng.normal(size=problem.d)
    lam_old = problem.restored_lambda(w_old, problem.sigma.copy()).value
    w = w_old + 0.03 * rng.normal(size=problem.d)
    v = rng.normal(size=problem.d)
    v /= max(float(np.linalg.norm(v)), 1e-12)
    mu = 7.5
    eps = 1e-6
    grad, _, _ = ppa_reduced_gradient(problem, w, w_old, lam_old, mu)
    fd = (ppa_objective(problem, w + eps * v, w_old, lam_old, mu) - ppa_objective(problem, w - eps * v, w_old, lam_old, mu)) / (2.0 * eps)
    err = abs(float(grad @ v) - fd)
    rows.append(_record("ppa_reduced_gradient_fd", err < 5e-5, err))
    return rows


def ppa_hessian_tests(rng: np.random.Generator) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    loss, _ = make_squared_loss(50, 6, 919, kappa=6.0, tau_tie=1e-3, reg=1e-4)
    problem = SpectralProblem("ppa_hessian_test", loss, make_spectrum("exp_decay", loss.n, 3.0), 919)
    w_old = 0.1 * rng.normal(size=problem.d)
    lam_old = problem.restored_lambda(w_old, problem.sigma.copy()).value
    w = w_old + 0.02 * rng.normal(size=problem.d)
    v = rng.normal(size=problem.d)
    v /= max(float(np.linalg.norm(v)), 1e-12)
    mu = 9.0
    eps = 1e-6
    hv = ppa_hessian_matvec(problem, w, lam_old, mu, v)
    gp, _, _ = ppa_reduced_gradient(problem, w + eps * v, w_old, lam_old, mu)
    gm, _, _ = ppa_reduced_gradient(problem, w - eps * v, w_old, lam_old, mu)
    fd = (gp - gm) / (2.0 * eps)
    err = float(np.linalg.norm(hv - fd) / max(1.0, np.linalg.norm(fd)))
    rows.append(_record("ppa_hessian_matvec_fd", err < 2e-4, err))
    return rows


def ppa_fallback_tests(rng: np.random.Generator) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    loss, _ = make_squared_loss(44, 5, 920, kappa=12.0, tau_tie=1e-4, reg=1e-4)
    problem = SpectralProblem("ppa_fallback_test", loss, make_spectrum("topk", loss.n, 0.15), 920)
    w = 0.15 * rng.normal(size=problem.d)
    lam = problem.restored_lambda(w, problem.sigma.copy()).value
    params = AlgorithmParams(
        ppa_kappa1=5.0,
        ppa_beta=0.5,
        ppa_c=10.0,
        ppa_max_inner_iters=4,
        ppa_cg_rtol=1e-10,
        ppa_cg_atol=1e-12,
    )
    one = ppa_fallback_one_shot(problem, w, lam, 0, params)
    inner = ppa_fallback_inner(problem, w, lam, 0, params)
    warm = ppa_fallback_inner(problem, w, lam, 0, params, initial_w=w + 0.01 * rng.normal(size=problem.d))
    one_feas = feasibility_violations(one.lam, problem.sigma)["max"]
    inner_feas = feasibility_violations(inner.lam, problem.sigma)["max"]
    warm_feas = feasibility_violations(warm.lam, problem.sigma)["max"]
    rows.append(_record("ppa_one_shot_finite", np.isfinite(one.residual_norm) and np.isfinite(one.ppa_residual), one.ppa_residual))
    rows.append(_record("ppa_inner_finite", np.isfinite(inner.residual_norm) and np.isfinite(inner.ppa_residual), inner.ppa_residual))
    rows.append(_record("ppa_inner_warm_start_finite", np.isfinite(warm.residual_norm) and np.isfinite(warm.ppa_residual), warm.ppa_residual))
    rows.append(_record("ppa_multiplier_feasible", max(one_feas, inner_feas, warm_feas) < 1e-8, max(one_feas, inner_feas, warm_feas)))
    rows.append(_record("ppa_certificate_scaled_finite", np.isfinite(one.ppa_residual * one.mu * one.mu) and np.isfinite(inner.ppa_residual * inner.mu * inner.mu), ""))
    return rows


def capr_safety_tests(rng: np.random.Generator) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    loss, _ = make_squared_loss(36, 5, 931, kappa=8.0, tau_tie=1e-4, reg=1e-4)
    problem = SpectralProblem("capr_safety_test", loss, make_spectrum("topk", loss.n, 0.20), 931)
    w = 0.10 * rng.normal(size=problem.d)
    lam = problem.restored_lambda(w, problem.sigma.copy()).value
    rk = problem.residual_norm(w, lam)
    params = AlgorithmParams(
        capr_sigma_grid=(0.0, 1e-2),
        capr_mu_profile="fixed",
        capr_mu_fixed=4.0,
        capr_mu_retry_cap=8.0,
        capr_max_retry=1,
        capr_eta_profile="linear",
        capr_eta_floor=1e-8,
        capr_theta_rel=1.0,
        capr_theta_mu=1.0,
        capr_summable_c0=1.0,
        ppa_max_inner_iters=5,
        ppa_cg_rtol=1e-10,
        ppa_cg_atol=1e-12,
        ppa_use_one_shot_init=False,
    )
    result = capr_repair_step(problem, w, lam, 0, params, rk, direct_only=False)
    if result.accepted and result.ppa is not None:
        grad, lam_check, _ = ppa_reduced_gradient(problem, result.ppa.w, w, lam, result.ppa.mu, result.ppa.mu_lambda)
        cert = float(np.linalg.norm(grad))
        feas = feasibility_violations(result.ppa.lam, problem.sigma)["max"]
        rows.append(_record("capr_accept_certificate", cert <= result.ppa.target * (1.0 + 1e-10) + 1e-14, cert / max(result.ppa.target, 1e-300)))
        rows.append(_record("capr_accept_lambda_recomputed", np.allclose(lam_check, result.ppa.lam, atol=1e-10, rtol=1e-10), float(np.linalg.norm(lam_check - result.ppa.lam))))
        rows.append(_record("capr_accept_lambda_feasible", feas < 1e-8, feas))
    else:
        rows.append(_record("capr_accept_certificate", False, result.status))
        rows.append(_record("capr_accept_lambda_recomputed", False, result.status))
        rows.append(_record("capr_accept_lambda_feasible", False, result.status))

    fail_params = replace(
        params,
        capr_warm_start_ppa_inner=False,
        capr_eta_profile="quadratic",
        capr_eta_floor=0.0,
        capr_theta_rel=1e-30,
        capr_theta_quad=1e-30,
        capr_max_retry=0,
        capr_max_model_iters=1,
    )
    failed = capr_repair_step(problem, w, lam, 0, fail_params, rk, direct_only=True)
    rows.append(_record("capr_fail_no_certified_state", (not failed.accepted) and failed.ppa is None, failed.status))
    return rows

def trace_tests() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    loss, _ = make_squared_loss(30, 4, 321, kappa=10.0, tau_tie=1e-6, reg=1e-5)
    problem = SpectralProblem("trace_test", loss, make_spectrum("topk", loss.n, 0.1), 321)
    params = AlgorithmParams(max_outer=5, max_inner=80, time_limit=5.0, tol=1e-12)
    for method in ["eg_only", "hybrid_full", "hybrid_line_fixed", "hybrid_line_armijo", "hybrid_line_residual_only", "hybrid_ppa_one_shot", "hybrid_ppa_inner", "hybrid_ppa_block_inner", "hybrid_capr_warmstart"]:
        trace = run_method(problem, method, params)
        rows.append(_record(f"trace_events_{method}", allowed_trace_events(trace), len(trace)))
        active = [row for row in trace if row.get("event_type") not in {"INIT", "STOP"}]
        required_fields = all(
            "eg_fallback_status" in row
            and "compat_effective_ratio" in row
            and "compat_threshold" in row
            and "linear_forcing_effective_bound" in row
            and "linear_forcing_effective_ratio" in row
            and "forcing_floor_active" in row
            for row in active
        )
        rows.append(_record(f"trace_diagnostic_fields_{method}", required_fields, len(active)))
        eg_rows = [row for row in active if row.get("event_type") == "EG_FALLBACK"]
        eg_status_ok = all(str(row.get("eg_fallback_status", "")).startswith("EG_FALLBACK_") for row in eg_rows)
        rows.append(_record(f"trace_eg_status_{method}", eg_status_ok, len(eg_rows)))
        ppa_rows = [row for row in active if row.get("event_type") == "PPA_FALLBACK"]
        ppa_status_ok = all(
            str(row.get("ppa_status", "")).startswith("PPA_")
            and isinstance(row.get("ppa_residual_scaled"), (int, float))
            and "accepted_ppa_tolerance" in row
            for row in ppa_rows
        )
        rows.append(_record(f"trace_ppa_status_{method}", ppa_status_ok, len(ppa_rows)))
        trial_rows = [
            row
            for row in active
            if isinstance(row.get("compat_norm"), (int, float))
            and isinstance(row.get("compat_threshold"), (int, float))
            and isinstance(row.get("compat_effective_ratio"), (int, float))
        ]
        effective_ok = all(
            abs(float(row["compat_effective_ratio"]) - float(row["compat_norm"]) / max(float(row["compat_threshold"]), np.finfo(float).tiny)) <= 1e-12
            for row in trial_rows
        )
        rows.append(_record(f"trace_effective_compatibility_{method}", effective_ok, len(trial_rows)))
        if method.startswith("hybrid"):
            one_theta_per_outer = all(str(row.get("theta_event", "")).startswith("THETA_") for row in active)
            no_inner_theta_rows = all("theta_next" in row for row in active)
            rows.append(_record(f"trace_theta_once_{method}", one_theta_per_outer and no_inner_theta_rows, len(active)))
            numeric = [
                row
                for row in active
                if isinstance(row.get("theta_k"), (int, float))
                and isinstance(row.get("theta_next"), (int, float))
            ]
            linked = all(abs(float(prev["theta_next"]) - float(cur["theta_k"])) <= 1e-14 for prev, cur in zip(numeric, numeric[1:]))
            rows.append(_record(f"trace_theta_transition_{method}", linked, len(numeric)))
    return rows


def run_all_tests(output_root: Path) -> pd.DataFrame:
    rng = np.random.default_rng(20260529)
    rows: list[dict[str, object]] = []
    for func in [projection_tests, hs_jacobian_tests, loss_tests, ridge_convention_tests, residual_schur_tests, ppa_gradient_tests, ppa_hessian_tests, ppa_fallback_tests, capr_safety_tests]:
        rows.extend(func(rng))
    rows.extend(hs_candidate_projector_tests())
    rows.extend(theta_tests())
    rows.extend(diagnostic_field_tests())
    rows.extend(trace_tests())
    frame = pd.DataFrame(rows)
    path = output_root / "results" / "summary" / "correctness_tests.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame
