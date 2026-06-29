"""Explore Normal-Cell Corrected SSN variants on the paper no-ridge suite.

This is an experiment wrapper.  It does not change the main Hybrid SSN
implementation in ``algorithms.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np


ROOT = Path(__file__).resolve().parent
PACKAGE_PARENT = ROOT.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from full_exp_line.algorithms import (  # noqa: E402
    AlgorithmParams,
    _line_residual_pass,
    _trial,
    candidate_projectors,
    compute_direction,
    direction_quality_rho,
    eg_fallback,
    initial_kappa,
    initial_theta,
    run_method,
    update_ssn0516_kappa,
    update_theta,
)
from full_exp_line.experiments import ProblemSpec, build_problem, default_params, default_specs  # noqa: E402
from full_exp_line.projection import ProjectionResult, copy_projection_with_blocks, feasibility_violations  # noqa: E402
from full_exp_line.spectral import SpectralProblem  # noqa: E402


METHOD_COLORS = {
    "hybrid_full": "#0072B2",
    "ncc_pilot": "#009E73",
    "ncc_more_candidates": "#56B4E9",
    "ncc_nonincrease": "#E69F00",
    "ncc_local95": "#CC79A7",
    "ncc_compat10": "#D55E00",
    "ncc_aggressive": "#000000",
}
METHOD_LABELS = {
    "hybrid_full": "Hybrid",
    "ncc_pilot": "NCC pilot",
    "ncc_more_candidates": "NCC more cand.",
    "ncc_nonincrease": "NCC noninc.",
    "ncc_local95": "NCC local95",
    "ncc_compat10": "NCC compat10",
    "ncc_aggressive": "NCC aggressive",
}


@dataclass(frozen=True)
class NCCConfig:
    name: str = "ncc_pilot"
    max_candidates: int = 3
    c_gap: float = 10.0
    tau_gap_abs: float = 1e-12
    tau_gap_rel_cap: float = 1e-2
    correction_norm_cap: float = 5.0
    residual_inflation_cap: float = 2.0
    feasibility_tol: float = 1e-10
    max_extra_schur_solves: int = 3
    candidate_policy: str = "pilot"
    residual_global_q: float = 0.9
    residual_corr_q: float = math.inf
    compatibility_multiplier: float = 1.0
    restore_trial: bool = True


def include_problem(spec: ProblemSpec) -> bool:
    return "maxloss" not in spec.problem_id and spec.spectrum != "max_loss"


def params_for_suite(
    suite: str,
    *,
    time_limit: float,
    max_outer: int | None,
    max_inner: int | None,
    tol: float,
    precision: bool,
) -> AlgorithmParams:
    params = replace(default_params(suite), time_limit=time_limit, tol=tol, secondary_tol=tol)
    if max_outer is not None:
        params = replace(params, max_outer=max_outer)
    if max_inner is not None:
        params = replace(params, max_inner=max_inner)
    if precision:
        params = replace(
            params,
            cg_rtol=min(params.cg_rtol, 1e-11),
            cg_atol=min(params.cg_atol, 1e-14),
            forcing_abs_floor=min(params.forcing_abs_floor, 1e-14),
            projector_tol=min(params.projector_tol, 1e-12),
            max_projector_candidates=max(params.max_projector_candidates, 256),
        )
    return params


def ncc_profile(name: str) -> NCCConfig:
    base = NCCConfig(name=name)
    if name == "ncc_pilot":
        return base
    if name == "ncc_more_candidates":
        return replace(
            base,
            max_candidates=16,
            c_gap=100.0,
            tau_gap_rel_cap=0.1,
            max_extra_schur_solves=16,
            candidate_policy="expanded",
            residual_global_q=0.9,
        )
    if name == "ncc_nonincrease":
        return replace(
            base,
            max_candidates=16,
            c_gap=100.0,
            tau_gap_rel_cap=0.1,
            correction_norm_cap=10.0,
            residual_inflation_cap=3.0,
            max_extra_schur_solves=16,
            candidate_policy="expanded",
            residual_global_q=1.0,
        )
    if name == "ncc_local95":
        return replace(
            base,
            max_candidates=16,
            c_gap=100.0,
            tau_gap_rel_cap=0.1,
            correction_norm_cap=10.0,
            residual_inflation_cap=3.0,
            max_extra_schur_solves=16,
            candidate_policy="expanded",
            residual_global_q=1.0,
            residual_corr_q=0.95,
        )
    if name == "ncc_compat10":
        return replace(
            base,
            max_candidates=16,
            c_gap=100.0,
            tau_gap_rel_cap=0.1,
            correction_norm_cap=10.0,
            residual_inflation_cap=3.0,
            max_extra_schur_solves=16,
            candidate_policy="expanded",
            residual_global_q=1.0,
            compatibility_multiplier=10.0,
        )
    if name == "ncc_aggressive":
        return replace(
            base,
            max_candidates=32,
            c_gap=1000.0,
            tau_gap_rel_cap=1.0,
            correction_norm_cap=50.0,
            residual_inflation_cap=10.0,
            max_extra_schur_solves=32,
            candidate_policy="expanded",
            residual_global_q=1.0,
            residual_corr_q=1.0,
            compatibility_multiplier=10.0,
        )
    raise ValueError(f"unknown NCC profile: {name}")


def write_csv_union(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def block_levels(proj: ProjectionResult) -> np.ndarray:
    theta = np.asarray(proj.theta_sorted, dtype=float)
    return np.asarray([float(theta[start:end].mean()) for start, end in proj.blocks], dtype=float)


def merge_blocks(blocks: tuple[tuple[int, int], ...], merge_gap_indices: list[int]) -> tuple[tuple[int, int], ...]:
    if not merge_gap_indices:
        return blocks
    merge_set = {int(i) for i in merge_gap_indices}
    out: list[tuple[int, int]] = []
    start = blocks[0][0]
    for idx, (_, end) in enumerate(blocks):
        if idx in merge_set:
            continue
        out.append((start, end))
        if idx + 1 < len(blocks):
            start = blocks[idx + 1][0]
    return tuple(out)


def _add_candidate_spec(
    specs: list[tuple[str, list[int]]],
    seen_specs: set[tuple[int, ...]],
    name: str,
    indices: list[int],
) -> None:
    key = tuple(sorted({int(i) for i in indices}))
    if not key or key in seen_specs:
        return
    seen_specs.add(key)
    specs.append((name, list(key)))


def build_normal_cell_candidates(
    proj: ProjectionResult,
    u: np.ndarray,
    r_k: float,
    config: NCCConfig,
) -> list[dict[str, Any]]:
    blocks = tuple(proj.blocks)
    if len(blocks) <= 1:
        return []
    levels = block_levels(proj)
    gaps = np.maximum(np.diff(levels), 0.0)
    scale_u = max(1.0, float(np.linalg.norm(u, ord=np.inf)))
    tau_gap = max(
        config.tau_gap_abs * scale_u,
        min(config.tau_gap_rel_cap * scale_u, config.c_gap * float(r_k)),
    )
    near = [int(i) for i, gap in enumerate(gaps) if float(gap) <= tau_gap]
    if not near:
        return []

    by_gap = sorted(near, key=lambda idx: float(gaps[idx]))
    specs: list[tuple[str, list[int]]] = []
    seen_specs: set[tuple[int, ...]] = set()
    _add_candidate_spec(specs, seen_specs, "merge_all_near", near)
    _add_candidate_spec(specs, seen_specs, "merge_single_smallest", [by_gap[0]])
    if len(by_gap) >= 2:
        _add_candidate_spec(specs, seen_specs, "merge_second_smallest", [by_gap[1]])

    if config.candidate_policy == "expanded":
        for rank, idx in enumerate(by_gap):
            _add_candidate_spec(specs, seen_specs, f"merge_single_rank{rank}", [idx])
        for width in range(2, min(6, len(by_gap)) + 1):
            _add_candidate_spec(specs, seen_specs, f"merge_top{width}_smallest", by_gap[:width])
        near_by_index = sorted(near)
        for width in (2, 3):
            for start_pos in range(0, max(0, len(near_by_index) - width + 1)):
                window = near_by_index[start_pos : start_pos + width]
                if window[-1] - window[0] == width - 1:
                    _add_candidate_spec(specs, seen_specs, f"merge_adjacent{width}", window)

    out: list[dict[str, Any]] = []
    seen_blocks = {blocks}
    for candidate_type, merge_indices in specs:
        merged = merge_blocks(blocks, merge_indices)
        if merged in seen_blocks:
            continue
        seen_blocks.add(merged)
        out.append(
            {
                "candidate_type": candidate_type,
                "blocks": merged,
                "merged_gap_indices": merge_indices,
                "tau_gap": float(tau_gap),
                "min_gap": float(min(gaps[idx] for idx in merge_indices)),
                "num_original_blocks": len(blocks),
                "num_candidate_blocks": len(merged),
            }
        )
        if len(out) >= config.max_candidates:
            break
    return out


def snap_lambda_candidate(
    problem: SpectralProblem,
    w: np.ndarray,
    lam: np.ndarray,
    proj: ProjectionResult,
    candidate_blocks: tuple[tuple[int, int], ...],
    config: NCCConfig,
) -> dict[str, Any]:
    normal_sorted = np.asarray(proj.theta_sorted, dtype=float).copy()
    snapped_sorted = normal_sorted.copy()
    for start, end in candidate_blocks:
        snapped_sorted[start:end] = float(normal_sorted[start:end].mean())

    u_snap_sorted = np.asarray(proj.value, dtype=float)[proj.sorted_indices] + snapped_sorted
    u_snap = np.empty_like(u_snap_sorted)
    u_snap[proj.sorted_indices] = u_snap_sorted
    u_current = lam + problem.losses(w)
    lambda_tilde = lam + (u_snap - u_current)

    violation = feasibility_violations(lambda_tilde, problem.sigma)
    if float(violation["max"]) <= config.feasibility_tol:
        lambda_corr = lambda_tilde
        lambda_projection_norm = 0.0
    else:
        lambda_corr = problem.project_lambda(lambda_tilde).value
        lambda_projection_norm = float(np.linalg.norm(lambda_corr - lambda_tilde))

    return {
        "lambda_corr": lambda_corr,
        "correction_norm": float(np.linalg.norm(lambda_corr - lam)),
        "lambda_projection_norm": lambda_projection_norm,
    }


def append_trace_row(
    rows: list[dict[str, Any]],
    problem: SpectralProblem,
    *,
    method: str,
    k: int,
    elapsed: float,
    cumulative: float,
    event_type: str,
    w: np.ndarray,
    lam: np.ndarray,
    extra: dict[str, Any] | None = None,
) -> None:
    row = {
        "problem_id": problem.problem_id,
        "method": method,
        "k": int(k),
        "time_sec": float(elapsed),
        "cum_time_sec": float(cumulative),
        "residual_norm": float(problem.residual_norm(w, lam)),
        "objective": float(problem.objective(w)),
        "event_type": event_type,
        "n": int(problem.n),
        "d": int(problem.d),
    }
    if extra:
        row.update(extra)
    rows.append(row)


def residual_accepts(trial_residual: float, r_k: float, r_corr: float, config: NCCConfig) -> bool:
    bounds = []
    if math.isfinite(config.residual_global_q):
        bounds.append(config.residual_global_q * r_k)
    if math.isfinite(config.residual_corr_q):
        bounds.append(config.residual_corr_q * r_corr)
    if not bounds:
        return True
    return trial_residual <= min(bounds)


def run_ncc_ssn(
    problem: SpectralProblem,
    params: AlgorithmParams,
    config: NCCConfig,
    output_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    method = config.name
    w = np.zeros(problem.d, dtype=float)
    lam = problem.restored_lambda(w, problem.sigma.copy()).value
    theta_k = initial_theta(params)
    kappa_k = initial_kappa(params)
    rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    start = perf_counter()
    cumulative = 0.0
    deadline = start + params.time_limit if params.time_limit > 0 else None
    termination = "max_outer"

    append_trace_row(rows, problem, method=method, k=-1, elapsed=0.0, cumulative=0.0, event_type="INIT", w=w, lam=lam)
    final_k = -1

    for k in range(params.max_outer):
        if deadline is not None and perf_counter() >= deadline:
            termination = "time_limit"
            break
        r_k = problem.residual_norm(w, lam)
        if r_k <= params.tol:
            termination = "residual_tolerance"
            final_k = k
            append_trace_row(rows, problem, method=method, k=k, elapsed=0.0, cumulative=cumulative, event_type="STOP", w=w, lam=lam)
            break

        step_start = perf_counter()
        original_w = w.copy()
        original_lam = lam.copy()
        accepted = False
        event = "EG_FALLBACK"
        default_attempts = 0
        corrected_attempts = 0
        reject_reason = ""
        first_direction_for_theta = None

        for candidate_name, projector in candidate_projectors(
            problem,
            w,
            lam,
            tol=params.projector_tol,
            max_free_cuts_full_enum=params.max_free_cuts_full_enum,
            max_projector_candidates=params.max_projector_candidates,
        ):
            default_attempts += 1
            direction = compute_direction(
                problem,
                w,
                lam,
                r_k,
                params,
                projector,
                candidate_name,
                theta_k=theta_k,
                kappa_k=kappa_k,
            )
            if first_direction_for_theta is None and direction.ok:
                first_direction_for_theta = direction
            if not direction.ok or not np.all(np.isfinite(direction.dw)) or not np.all(np.isfinite(direction.dlam)):
                reject_reason = direction.message or "linear_solve"
                continue
            trial = _trial(problem, w, lam, direction, r_k, 1.0, params, restore=True)
            compat_pass = float(trial["compat_effective_ratio"]) <= 1.0
            residual_pass = _line_residual_pass("hybrid_full", float(trial["residual_norm"]), r_k, 1.0, params)
            if compat_pass and residual_pass:
                w = np.asarray(trial["w"], dtype=float)
                lam = np.asarray(trial["lam"], dtype=float)
                accepted = True
                event = "SSN_FULL"
                reject_reason = "none"
                break
            reject_reason = "compatibility" if not compat_pass else "residual"

        if first_direction_for_theta is not None:
            rho_k = direction_quality_rho(problem, original_w, original_lam, first_direction_for_theta)
            theta_k, _ = update_theta(theta_k, float(rho_k), params)
            kappa_k, _ = update_ssn0516_kappa(kappa_k, float(rho_k), params)

        if not accepted:
            u_k = original_lam + problem.losses(original_w)
            base_proj = problem.project_lambda(u_k)
            candidates = build_normal_cell_candidates(base_proj, u_k, r_k, config)
            for cid, candidate in enumerate(candidates):
                if corrected_attempts >= config.max_extra_schur_solves:
                    break
                event_common = {
                    "outer_iter": k,
                    "method": method,
                    "candidate_id": cid,
                    "candidate_type": candidate["candidate_type"],
                    "num_original_blocks": candidate["num_original_blocks"],
                    "num_candidate_blocks": candidate["num_candidate_blocks"],
                    "min_gap": candidate["min_gap"],
                    "tau_gap": candidate["tau_gap"],
                    "merged_gap_indices": candidate["merged_gap_indices"],
                    "r_k": float(r_k),
                }
                snapped = snap_lambda_candidate(problem, original_w, original_lam, base_proj, candidate["blocks"], config)
                lambda_corr = np.asarray(snapped["lambda_corr"], dtype=float)
                correction_norm = float(snapped["correction_norm"])
                r_corr = problem.residual_norm(original_w, lambda_corr)
                pre_extra = {
                    **event_common,
                    "r_corr": r_corr,
                    "correction_norm": correction_norm,
                    "correction_norm_over_r": correction_norm / max(r_k, 1e-300),
                    "lambda_projection_norm": float(snapped["lambda_projection_norm"]),
                }
                if correction_norm > config.correction_norm_cap * r_k:
                    candidate_rows.append({**pre_extra, "event": "correction_pre_reject", "reject_reason": "correction_norm_cap"})
                    continue
                if r_corr > config.residual_inflation_cap * r_k:
                    candidate_rows.append({**pre_extra, "event": "correction_pre_reject", "reject_reason": "residual_inflation_cap"})
                    continue

                u_corr = lambda_corr + problem.losses(original_w)
                corr_proj_base = problem.project_lambda(u_corr)
                if not np.array_equal(corr_proj_base.sorted_indices, base_proj.sorted_indices):
                    candidate_rows.append({**pre_extra, "event": "correction_pre_reject", "reject_reason": "sorting_changed"})
                    continue

                corrected_attempts += 1
                corr_projector = copy_projection_with_blocks(corr_proj_base, candidate["blocks"])
                direction = compute_direction(
                    problem,
                    original_w,
                    lambda_corr,
                    r_corr,
                    params,
                    corr_projector,
                    f"ncc_{candidate['candidate_type']}",
                    theta_k=theta_k,
                    kappa_k=kappa_k,
                )
                if not direction.ok or not np.all(np.isfinite(direction.dw)) or not np.all(np.isfinite(direction.dlam)):
                    candidate_rows.append(
                        {
                            **pre_extra,
                            "event": "corrected_ssn_reject",
                            "reject_reason": direction.message or "linear_solve",
                            "schur_cg_iters": direction.cg_iters,
                        }
                    )
                    continue
                trial = _trial(problem, original_w, lambda_corr, direction, r_corr, 1.0, params, restore=config.restore_trial)
                compat_pass = float(trial["compat_effective_ratio"]) <= config.compatibility_multiplier
                residual_pass = residual_accepts(float(trial["residual_norm"]), r_k, r_corr, config)
                candidate_log = {
                    **pre_extra,
                    "compat_norm": float(trial["compat_norm"]),
                    "compat_ratio": float(trial["compat_ratio"]),
                    "compat_effective_ratio": float(trial["compat_effective_ratio"]),
                    "residual_ratio_to_rk": float(trial["residual_norm"]) / max(r_k, 1e-300),
                    "residual_ratio_to_rcorr": float(trial["residual_norm"]) / max(r_corr, 1e-300),
                    "schur_cg_iters": direction.cg_iters,
                    "r_next": float(trial["residual_norm"]),
                    "reject_reason": "none" if compat_pass and residual_pass else ("compatibility" if not compat_pass else "residual"),
                }
                if compat_pass and residual_pass:
                    w = np.asarray(trial["w"], dtype=float)
                    lam = np.asarray(trial["lam"], dtype=float)
                    accepted = True
                    event = "NCC_SSN_FULL"
                    candidate_rows.append({**candidate_log, "event": "corrected_ssn_accept"})
                    break
                candidate_rows.append({**candidate_log, "event": "corrected_ssn_reject"})

        eg_stats: dict[str, Any] = {}
        if not accepted:
            w, lam, eg_stats = eg_fallback(problem, original_w, original_lam, r_k, params, deadline)
            event = "EG_FALLBACK"

        step_time = perf_counter() - step_start
        cumulative += step_time
        final_k = k
        append_trace_row(
            rows,
            problem,
            method=method,
            k=k,
            elapsed=step_time,
            cumulative=cumulative,
            event_type=event,
            w=w,
            lam=lam,
            extra={
                "default_attempts": default_attempts,
                "corrected_attempts": corrected_attempts,
                "reject_reason_full": reject_reason,
                "eg_inner_iters": int(eg_stats.get("eg_inner_iters", 0) or 0),
                "eg_fallback_status": eg_stats.get("eg_fallback_status", ""),
            },
        )
    else:
        termination = "max_outer"

    if rows[-1]["event_type"] != "STOP":
        r_final = problem.residual_norm(w, lam)
        if r_final <= params.tol:
            termination = "residual_tolerance"
            append_trace_row(rows, problem, method=method, k=final_k + 1, elapsed=0.0, cumulative=cumulative, event_type="STOP", w=w, lam=lam)
    rows[-1]["termination_reason"] = termination
    return rows, candidate_rows


def trace_points(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        event = str(row.get("event_type", ""))
        if event not in {"INIT", "SSN_FULL", "NCC_SSN_FULL", "EG_FALLBACK", "STOP", "FAIL"}:
            continue
        k_value = int(float(row.get("k", 0) or 0))
        out.append(
            {
                "iteration": max(0, k_value + (0 if event in {"INIT", "STOP"} else 1)),
                "time": float(row.get("cum_time_sec", 0.0) or 0.0),
                "residual": float(row.get("residual_norm", math.inf)),
                "event_type": event,
            }
        )
    return out


def summarize_trace(problem: SpectralProblem, method: str, rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]], wall: float, report_tol: float) -> dict[str, Any]:
    active = [row for row in rows if str(row.get("event_type", "")) not in {"INIT", "STOP"}]
    residuals = [float(row.get("residual_norm", math.inf)) for row in rows]
    final = rows[-1]
    return {
        "problem_id": problem.problem_id,
        "method": method,
        "method_label": METHOD_LABELS.get(method, method),
        "success": min(residuals) <= report_tol,
        "final_residual": float(final.get("residual_norm", math.inf)),
        "min_residual": float(min(residuals)),
        "wall_time": float(wall),
        "trace_time": float(final.get("cum_time_sec", wall) or wall),
        "outer_iterations": len(active),
        "ssn_full_steps": sum(str(row.get("event_type", "")) == "SSN_FULL" for row in active),
        "ncc_full_steps": sum(str(row.get("event_type", "")) == "NCC_SSN_FULL" for row in active),
        "eg_fallback_steps": sum(str(row.get("event_type", "")) == "EG_FALLBACK" for row in active),
        "eg_inner_steps": sum(int(float(row.get("eg_inner_iters") or 0)) for row in active),
        "termination_reason": str(final.get("termination_reason") or final.get("event_type", "")),
        "ncc_candidate_attempts": sum(1 for row in candidate_rows if row.get("event") != "correction_pre_reject"),
        "ncc_candidate_accepts": sum(1 for row in candidate_rows if row.get("event") == "corrected_ssn_accept"),
        "ncc_pre_rejects": sum(1 for row in candidate_rows if row.get("event") == "correction_pre_reject"),
        "n": int(problem.n),
        "d": int(problem.d),
        "seed": int(problem.seed),
        "loss_type": str(problem.metadata.get("loss_type", "")),
        "spectrum": str(problem.metadata.get("spectrum", "")),
    }


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    suite = str(job["suite"])
    problem_id = str(job["problem_id"])
    method = str(job["method"])
    output_root = Path(job["output_root"])
    params = params_for_suite(
        suite,
        time_limit=float(job["time_limit"]),
        max_outer=int(job["max_outer"]) if job["max_outer"] is not None else None,
        max_inner=int(job["max_inner"]) if job["max_inner"] is not None else None,
        tol=float(job["report_tol"]),
        precision=bool(job["precision"]),
    )
    specs = {spec.problem_id: spec for spec in default_specs(suite) if include_problem(spec)}
    problem = build_problem(specs[problem_id])
    run_dir = output_root / "runs" / problem_id / method
    run_dir.mkdir(parents=True, exist_ok=True)

    start = perf_counter()
    if method == "hybrid_full":
        rows = run_method(problem, "hybrid_full", params, output_dir=run_dir)
        candidate_rows: list[dict[str, Any]] = []
    else:
        rows, candidate_rows = run_ncc_ssn(problem, params, ncc_profile(method), run_dir)
    wall = perf_counter() - start

    write_csv_union(run_dir / "trace.csv", rows)
    write_csv_union(run_dir / "plot_trace.csv", trace_points(rows))
    write_csv_union(run_dir / "candidate_events.csv", candidate_rows)
    summary = summarize_trace(problem, method, rows, candidate_rows, wall, float(job["report_tol"]))
    summary["trace_path"] = str(run_dir / "trace.csv")
    summary["plot_trace_path"] = str(run_dir / "plot_trace.csv")
    summary["candidate_events_path"] = str(run_dir / "candidate_events.csv") if candidate_rows else ""
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")
    return summary


def read_plot_trace(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            {
                "time": float(row["time"]),
                "iteration": float(row["iteration"]),
                "residual": float(row["residual"]),
                "event_type": row.get("event_type", ""),
            }
            for row in csv.DictReader(handle)
        ]


def plot_residual_grid(output_root: Path, summary_rows: list[dict[str, Any]], methods: list[str]) -> None:
    problem_ids = sorted({str(row["problem_id"]) for row in summary_rows})
    ncols = 4
    nrows = int(math.ceil(len(problem_ids) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 2.55 * nrows), sharey=True)
    axes_flat = np.ravel(axes)
    by_key = {(str(row["problem_id"]), str(row["method"])): row for row in summary_rows}
    for ax, problem_id in zip(axes_flat, problem_ids):
        for method in methods:
            row = by_key.get((problem_id, method))
            if not row:
                continue
            points = read_plot_trace(Path(str(row.get("plot_trace_path", ""))))
            if not points:
                continue
            xs = np.array([point["time"] for point in points], dtype=float)
            ys = np.maximum(np.array([point["residual"] for point in points], dtype=float), np.finfo(float).tiny)
            ax.plot(
                xs,
                ys,
                label=METHOD_LABELS.get(method, method),
                color=METHOD_COLORS.get(method, None),
                linewidth=1.1,
                alpha=0.92,
            )
        ax.axhline(1e-12, color="0.25", linestyle=":", linewidth=0.8)
        ax.set_yscale("log")
        ax.set_title(problem_id, fontsize=8)
        ax.grid(True, which="major", color="0.88", linewidth=0.55)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.yaxis.set_minor_formatter(NullFormatter())
    for ax in axes_flat[len(problem_ids) :]:
        ax.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(methods), 4), frameon=False, fontsize=9)
    fig.supxlabel("time (s)", fontsize=10)
    fig.supylabel("residual R", fontsize=10)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "ncc_improvement_residual_by_time.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "ncc_improvement_residual_by_time.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_leaderboard(output_root: Path, overall_rows: list[dict[str, Any]]) -> None:
    rows = sorted(overall_rows, key=lambda r: (-int(r["success_count"]), float(r["median_min_residual"])))
    labels = [str(row["method_label"]) for row in rows]
    successes = [int(row["success_count"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    bars = ax.bar(labels, successes, color=[METHOD_COLORS.get(str(row["method"]), "0.4") for row in rows])
    ax.set_ylim(0, max(19, max(successes, default=0)) + 1)
    ax.set_ylabel("successes (R <= 1e-12)")
    ax.grid(True, axis="y", color="0.88", linewidth=0.6)
    ax.tick_params(axis="x", labelrotation=25)
    for bar, value in zip(bars, successes):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.25, str(value), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "ncc_improvement_leaderboard.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "ncc_improvement_leaderboard.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report(output_root: Path, summary_rows: list[dict[str, Any]], overall_rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    lines = [
        "# NCC-SSN Improvement Sweep",
        "",
        "This sweep compares the original pilot NCC wrapper with expanded normal-cell candidate sets and relaxed terminal residual acceptance.",
        "",
        "## Run Config",
        "",
        "```json",
        json.dumps(config, indent=2, allow_nan=True),
        "```",
        "",
        "## Leaderboard",
        "",
        "| Method | Success | Median min R | Median successful time | NCC accepts | EG fallbacks |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(overall_rows, key=lambda r: (-int(r["success_count"]), float(r["median_min_residual"]))):
        median_time = row["median_wall_time_success"]
        median_time_s = "" if not math.isfinite(float(median_time)) else f"{float(median_time):.3f}"
        lines.append(
            "| {method_label} | {success_count}/{problem_count} | {median_min_residual:.3e} | {median_time} | {total_ncc_accepts} | {total_eg_fallback_steps} |".format(
                **row,
                median_time=median_time_s,
            )
        )
    lines.extend(
        [
            "",
            "## Per-Problem Min Residual",
            "",
            "| Problem | Method | Success | Min R | Final R | Time | NCC accepts | EG | Termination |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in sorted(summary_rows, key=lambda r: (str(r["problem_id"]), str(r["method"]))):
        lines.append(
            "| {problem_id} | {method_label} | {success} | {min_residual:.3e} | {final_residual:.3e} | {wall_time:.2f} | {ncc_candidate_accepts} | {eg_fallback_steps} | {termination_reason} |".format(
                **row
            )
        )
    (output_root / "NCC_SSN_IMPROVEMENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="paper_no_ridge")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/ncc_ssn_improvement"))
    parser.add_argument("--methods", nargs="+", default=["hybrid_full", "ncc_pilot", "ncc_more_candidates", "ncc_nonincrease", "ncc_local95", "ncc_compat10"])
    parser.add_argument("--problem-ids", nargs="*", default=None)
    parser.add_argument("--time-limit", type=float, default=180.0)
    parser.add_argument("--max-outer", type=int, default=240)
    parser.add_argument("--max-inner", type=int, default=5000)
    parser.add_argument("--report-tol", type=float, default=1e-12)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--precision", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    specs = [spec for spec in default_specs(args.suite) if include_problem(spec)]
    if args.problem_ids:
        requested = set(args.problem_ids)
        specs = [spec for spec in specs if spec.problem_id in requested]
        missing = requested - {spec.problem_id for spec in specs}
        if missing:
            raise ValueError(f"unknown/excluded problem ids: {sorted(missing)}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    config = {
        "suite": args.suite,
        "methods": args.methods,
        "problem_count": len(specs),
        "time_limit": args.time_limit,
        "max_outer": args.max_outer,
        "max_inner": args.max_inner,
        "report_tol": args.report_tol,
        "precision": bool(args.precision),
        "ncc_profiles": {method: asdict(ncc_profile(method)) for method in args.methods if method != "hybrid_full"},
    }
    (args.output_root / "run_config.json").write_text(json.dumps(config, indent=2, allow_nan=True), encoding="utf-8")

    jobs = [
        {
            "suite": args.suite,
            "problem_id": spec.problem_id,
            "method": method,
            "time_limit": args.time_limit,
            "max_outer": args.max_outer,
            "max_inner": args.max_inner,
            "report_tol": args.report_tol,
            "precision": bool(args.precision),
            "output_root": str(args.output_root),
        }
        for spec in specs
        for method in args.methods
    ]

    started = perf_counter()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.max_workers))) as pool:
        futures = {pool.submit(run_job, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "problem_id": job["problem_id"],
                    "method": job["method"],
                    "method_label": METHOD_LABELS.get(str(job["method"]), str(job["method"])),
                    "success": False,
                    "final_residual": math.inf,
                    "min_residual": math.inf,
                    "wall_time": math.nan,
                    "trace_time": math.nan,
                    "outer_iterations": -1,
                    "ssn_full_steps": 0,
                    "ncc_full_steps": 0,
                    "eg_fallback_steps": 0,
                    "eg_inner_steps": 0,
                    "termination_reason": f"ERROR: {exc}",
                    "ncc_candidate_attempts": 0,
                    "ncc_candidate_accepts": 0,
                    "ncc_pre_rejects": 0,
                    "trace_path": "",
                    "plot_trace_path": "",
                    "candidate_events_path": "",
                    "n": 0,
                    "d": 0,
                    "seed": 0,
                    "loss_type": "",
                    "spectrum": "",
                }
            results.append(result)
            write_csv_union(args.output_root / "summary_live.csv", sorted(results, key=lambda r: (str(r["problem_id"]), str(r["method"]))))
            print(
                f"[{len(results):03d}/{len(jobs):03d}] {result['problem_id']} {result['method']} "
                f"success={result['success']} min={float(result['min_residual']):.3e} "
                f"time={float(result['wall_time']) if math.isfinite(float(result['wall_time'])) else math.nan:.2f}s "
                f"term={result['termination_reason']}",
                flush=True,
            )

    results_sorted = sorted(results, key=lambda r: (str(r["problem_id"]), str(r["method"])))
    write_csv_union(args.output_root / "summary.csv", results_sorted)

    overall_rows = []
    for method in args.methods:
        rows = [row for row in results_sorted if row["method"] == method]
        successes = [row for row in rows if bool(row["success"])]
        overall_rows.append(
            {
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "success_count": sum(bool(row["success"]) for row in rows),
                "problem_count": len(rows),
                "median_min_residual": float(np.median([float(row["min_residual"]) for row in rows])) if rows else math.nan,
                "median_wall_time_success": float(np.median([float(row["wall_time"]) for row in successes])) if successes else math.nan,
                "total_eg_fallback_steps": sum(int(row["eg_fallback_steps"]) for row in rows),
                "total_ncc_accepts": sum(int(row["ncc_candidate_accepts"]) for row in rows),
            }
        )
    write_csv_union(args.output_root / "overall.csv", overall_rows)
    plot_residual_grid(args.output_root, results_sorted, args.methods)
    plot_leaderboard(args.output_root, overall_rows)
    write_report(args.output_root, results_sorted, overall_rows, config)
    elapsed = perf_counter() - started
    (args.output_root / "elapsed.json").write_text(json.dumps({"elapsed_seconds": elapsed}, indent=2), encoding="utf-8")
    print(f"OUTPUT_ROOT {args.output_root.resolve()}")
    print(json.dumps(overall_rows, indent=2, allow_nan=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
