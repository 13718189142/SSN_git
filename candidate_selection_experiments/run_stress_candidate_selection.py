"""Sidecar hard-case experiments for candidate selection policies.

This script deliberately leaves the main solver files untouched.  It reuses the
current candidate generator and low-level SSN/EG helpers, but changes the
candidate acceptance policy for focused stress-case diagnostics.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from full_exp_line.algorithms import (  # noqa: E402
    AlgorithmParams,
    _trial,
    candidate_projectors,
    compute_direction,
    eg_fallback,
    initial_theta,
    regularization_mu,
)
from full_exp_line.experiments import build_problem, default_params, default_specs  # noqa: E402


PROBLEM_ID = "s1_restoration_stress_maxloss"
METHOD = "hybrid_line_armijo"


@dataclass(frozen=True)
class SelectionOptions:
    candidate_budget: int = 16
    ssn_useful_ratio: float = 0.90
    weak_accept_residual_threshold: float = 1e-10
    elite_residual_ratio: float = 0.20
    elite_compat_ratio: float = 0.10
    enable_dual_face: bool = False
    active_loss_tol: float = 1e-10
    dual_face_reg: float = 1e-12
    dual_face_r2_tol: float = 1e-8
    dual_face_min_improvement: float = 1e-12


SCENARIOS: dict[str, SelectionOptions] = {
    "best_pool8_useful090": SelectionOptions(candidate_budget=8, ssn_useful_ratio=0.90),
    "best_pool16_useful090": SelectionOptions(candidate_budget=16, ssn_useful_ratio=0.90),
    "best_pool16_useful095": SelectionOptions(candidate_budget=16, ssn_useful_ratio=0.95),
    "best_pool16_dual_useful090": SelectionOptions(
        candidate_budget=16,
        ssn_useful_ratio=0.90,
        enable_dual_face=True,
    ),
}


def stress_params(
    *,
    time_limit: float = 300.0,
    max_outer: int = 2000,
    max_inner: int = 20000,
) -> AlgorithmParams:
    return replace(
        default_params("paper"),
        max_outer=max_outer,
        max_inner=max_inner,
        time_limit=time_limit,
        rho_E=0.9,
        rho_N=0.999,
        gamma=0.8,
        m_ls=30,
        eta_ls=1e-6,
        eta_N=1.0,
        forcing_abs_floor=1e-12,
        compat_abs_tol=1e-12,
        projector_tol=1e-10,
        tol=1e-12,
    )


def stress_problem():
    specs = {spec.problem_id: spec for spec in default_specs("paper")}
    return build_problem(specs[PROBLEM_ID])


def residual_split(problem, w: np.ndarray, lam: np.ndarray) -> tuple[float, float, float]:
    r1, r2, _ = problem.residual_parts(w, lam)
    r1_norm = float(np.linalg.norm(r1))
    r2_norm = float(np.linalg.norm(r2))
    return r1_norm, r2_norm, r1_norm + r2_norm


def theta_from_selected_ratio(theta: float, ratio: float, alpha: float, params: AlgorithmParams) -> tuple[float, str]:
    if not math.isfinite(ratio):
        next_theta = min(params.theta_max, 10.0 * theta)
        return float(next_theta), "THETA_TRIAL_FAILSAFE"
    if ratio <= 0.2 and abs(alpha - 1.0) <= 1e-15:
        next_theta = max(params.theta_min, 0.5 * theta)
        return float(next_theta), "THETA_SELECTED_DECREASE"
    if ratio <= 0.8:
        return float(theta), "THETA_SELECTED_KEEP"
    if ratio <= 0.98:
        next_theta = min(params.theta_max, 2.0 * theta)
        return float(next_theta), "THETA_SELECTED_INCREASE_MILD"
    next_theta = min(params.theta_max, 10.0 * theta)
    return float(next_theta), "THETA_SELECTED_INCREASE_STRONG"


def compat_and_residual_pass(method: str, trial: dict[str, Any], rk: float, alpha: float, params: AlgorithmParams) -> tuple[bool, bool]:
    compat_pass = True
    if method != "hybrid_line_residual_only":
        compat_pass = float(trial["compat_effective_ratio"]) <= 1.0
    if method == "hybrid_line_armijo":
        residual_pass = float(trial["residual_norm"]) <= (1.0 - params.eta_ls * alpha) * rk
    else:
        residual_pass = float(trial["residual_norm"]) <= params.rho_N * rk
    return compat_pass, residual_pass


def tier_rank(candidate_name: str) -> int:
    if candidate_name.startswith("last_success"):
        return 0
    if candidate_name.startswith("current") or candidate_name.startswith("support"):
        return 1
    if candidate_name.startswith("active"):
        return 2
    return 3


def evaluate_candidate(
    problem,
    method: str,
    w: np.ndarray,
    lam: np.ndarray,
    rk: float,
    params: AlgorithmParams,
    candidate_name: str,
    projector,
    theta_k: float,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    direction = compute_direction(problem, w, lam, rk, params, projector, candidate_name, theta_k=theta_k)
    stats = {
        "candidate_name": candidate_name,
        "direction_ok": bool(direction.ok),
        "cg_iters": direction.cg_iters,
        "linear_eff": direction.linear_forcing_effective_ratio,
        "mu": direction.mu,
        "hvp_calls": direction.hvp_calls,
    }
    if not direction.ok or not np.all(np.isfinite(direction.dw)) or not np.all(np.isfinite(direction.dlam)):
        return None, stats

    accepted_trials: list[dict[str, Any]] = []
    for j in range(params.m_ls + 1):
        alpha = params.gamma**j
        trial = _trial(problem, w, lam, direction, rk, alpha, params, restore=True)
        compat_pass, residual_pass = compat_and_residual_pass(method, trial, rk, alpha, params)
        if compat_pass and residual_pass:
            accepted_trials.append(
                {
                    "candidate_name": candidate_name,
                    "direction": direction,
                    "projector": projector,
                    "trial": trial,
                    "line_search_j": j,
                    "alpha": float(alpha),
                    "residual_norm": float(trial["residual_norm"]),
                    "residual_ratio": float(trial["residual_ratio"]),
                    "compat_eff": float(trial["compat_effective_ratio"]),
                    "linear_eff": float(direction.linear_forcing_effective_ratio),
                    "cg_iters": int(direction.cg_iters),
                    "mu": float(direction.mu),
                    "hvp_calls": int(direction.hvp_calls),
                }
            )

    if not accepted_trials:
        return None, stats

    accepted_trials.sort(
        key=lambda item: (
            item["residual_norm"],
            item["compat_eff"],
            item["line_search_j"],
            tier_rank(str(item["candidate_name"])),
            item["linear_eff"],
        )
    )
    return accepted_trials[0], stats


def select_best(pool: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not pool:
        return None
    pool.sort(
        key=lambda item: (
            item["residual_norm"],
            item["compat_eff"],
            item["line_search_j"],
            tier_rank(str(item["candidate_name"])),
            item["linear_eff"],
        )
    )
    return pool[0]


def should_accept_selected(selected: dict[str, Any] | None, rk: float, params: AlgorithmParams, opts: SelectionOptions) -> bool:
    if selected is None:
        return False
    ratio = float(selected["residual_ratio"])
    if ratio <= opts.ssn_useful_ratio:
        return True
    return rk <= opts.weak_accept_residual_threshold


def solve_simplex_qp(G: np.ndarray, lam_old: np.ndarray, reg: float) -> np.ndarray:
    m = int(G.shape[0])
    lam_old = np.asarray(lam_old, dtype=float)
    if m == 1:
        return np.ones(1)

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        gt = G.T @ x
        diff = x - lam_old
        value = float(gt @ gt + reg * (diff @ diff))
        grad = 2.0 * (G @ gt + reg * diff)
        return value, grad

    constraints = [{"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0), "jac": lambda x: np.ones_like(x)}]
    bounds = [(0.0, 1.0)] * m
    result = minimize(
        fun=lambda x: objective(x)[0],
        x0=lam_old,
        jac=lambda x: objective(x)[1],
        bounds=bounds,
        constraints=constraints,
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 200, "disp": False},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        return lam_old
    x = np.maximum(np.asarray(result.x, dtype=float), 0.0)
    total = float(x.sum())
    if total <= 0:
        return lam_old
    return x / total


def maxloss_dual_face_correction(problem, w: np.ndarray, lam: np.ndarray, opts: SelectionOptions) -> tuple[np.ndarray, dict[str, Any]]:
    spectrum = str(problem.metadata.get("spectrum", ""))
    if spectrum != "max_loss":
        return lam, {"dual_face_applied": False, "dual_face_active_size": 0}

    losses = problem.losses(w)
    max_loss = float(np.max(losses))
    tol = opts.active_loss_tol * max(1.0, abs(max_loss))
    active = np.flatnonzero(losses >= max_loss - tol)
    if active.size <= 1:
        return lam, {"dual_face_applied": False, "dual_face_active_size": int(active.size)}

    r_old = problem.residual_norm(w, lam)
    lam_old = np.asarray(lam[active], dtype=float)
    if float(lam_old.sum()) > 0:
        lam_old = lam_old / float(lam_old.sum())
    else:
        lam_old = np.ones(active.size, dtype=float) / float(active.size)

    G = problem.loss.grad_matrix(w)[active, :]
    lam_active = solve_simplex_qp(G, lam_old, opts.dual_face_reg)
    lam_new = np.zeros_like(lam)
    lam_new[active] = lam_active

    r1_new, r2_new, r_new = residual_split(problem, w, lam_new)
    improved = r_new <= r_old - opts.dual_face_min_improvement
    r2_ok = r2_new <= opts.dual_face_r2_tol
    if improved and r2_ok:
        return lam_new, {
            "dual_face_applied": True,
            "dual_face_active_size": int(active.size),
            "dual_face_r_old": float(r_old),
            "dual_face_r_new": float(r_new),
            "dual_face_r1_new": float(r1_new),
            "dual_face_r2_new": float(r2_new),
        }
    return lam, {
        "dual_face_applied": False,
        "dual_face_active_size": int(active.size),
        "dual_face_r_old": float(r_old),
        "dual_face_r_new": float(r_new),
        "dual_face_r1_new": float(r1_new),
        "dual_face_r2_new": float(r2_new),
    }


def run_best_candidate_policy(
    output_root: Path,
    opts: SelectionOptions,
    scenario: str,
    params: AlgorithmParams,
    *,
    flush_every: int = 25,
) -> pd.DataFrame:
    output_root.mkdir(parents=True, exist_ok=True)
    raw_dir = output_root / "results" / "raw"
    summary_dir = output_root / "results" / "summary"
    fig_dir = output_root / "figures"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    problem = stress_problem()
    w = np.zeros(problem.d, dtype=float)
    lam = problem.restored_lambda(w, problem.sigma.copy()).value
    theta_k = initial_theta(params)
    start_run = perf_counter()
    deadline = start_run + params.time_limit if params.time_limit > 0 else None
    rows: list[dict[str, Any]] = []

    def flush_live(force: bool = False) -> None:
        if not rows:
            return
        if not force and flush_every > 0 and len(rows) % flush_every != 0:
            return
        frame = pd.DataFrame(rows)
        frame.to_csv(raw_dir / "traces_live.csv", index=False)
        last = rows[-1]
        heartbeat = {
            "scenario": scenario,
            "k": last.get("k"),
            "event_type": last.get("event_type"),
            "residual_norm": last.get("residual_norm"),
            "residual_r1_norm": last.get("residual_r1_norm"),
            "residual_r2_norm": last.get("residual_r2_norm"),
            "cum_time_sec": last.get("cum_time_sec"),
            "rows": len(rows),
        }
        (output_root / "heartbeat.json").write_text(json.dumps(heartbeat, indent=2), encoding="utf-8")
        print(
            "PROGRESS",
            scenario,
            "k=",
            heartbeat["k"],
            "event=",
            heartbeat["event_type"],
            "res=",
            f"{float(heartbeat['residual_norm']):.6e}",
            "r1=",
            f"{float(heartbeat['residual_r1_norm']):.6e}",
            "r2=",
            f"{float(heartbeat['residual_r2_norm']):.6e}",
            "time=",
            f"{float(heartbeat['cum_time_sec']):.1f}",
            flush=True,
        )

    def append_row(k: int, event: str, step_time: float, extra: dict[str, Any] | None = None) -> None:
        r1, r2, r = residual_split(problem, w, lam)
        row: dict[str, Any] = {
            "scenario": scenario,
            "problem_id": problem.problem_id,
            "method": METHOD,
            "k": k,
            "event_type": event,
            "time_sec": step_time,
            "cum_time_sec": perf_counter() - start_run,
            "residual_norm": r,
            "residual_r1_norm": r1,
            "residual_r2_norm": r2,
            "objective": problem.objective(w),
            "theta_k": theta_k,
            "mu_k": regularization_mu(r, theta_k, params),
            "target_residual": params.tol,
        }
        if extra:
            row.update(extra)
        rows.append(row)
        flush_live()

    append_row(-1, "INIT", 0.0)
    for k in range(params.max_outer):
        step_start = perf_counter()
        if opts.enable_dual_face:
            lam_new, dual_stats = maxloss_dual_face_correction(problem, w, lam, opts)
            lam = lam_new
        else:
            dual_stats = {"dual_face_applied": False, "dual_face_active_size": 0}

        r1, r2, rk = residual_split(problem, w, lam)
        if rk <= params.tol:
            append_row(k, "STOP", 0.0, {"termination_reason": "residual_tolerance"})
            break
        if deadline is not None and perf_counter() >= deadline:
            append_row(k, "FAIL", 0.0, {"termination_reason": "time_limit"})
            break

        previous_w = w.copy()
        previous_lam = lam.copy()
        pool: list[dict[str, Any]] = []
        candidate_stats: list[dict[str, Any]] = []
        candidate_count = 0
        hvp_calls_total = 0
        selected: dict[str, Any] | None = None

        for candidate_name, projector in candidate_projectors(
            problem,
            w,
            lam,
            tol=params.projector_tol,
            max_free_cuts_full_enum=params.max_free_cuts_full_enum,
            max_projector_candidates=params.max_projector_candidates,
        ):
            candidate_count += 1
            best_for_candidate, stats = evaluate_candidate(
                problem,
                METHOD,
                w,
                lam,
                rk,
                params,
                candidate_name,
                projector,
                theta_k,
            )
            candidate_stats.append(stats)
            hvp_calls_total += int(stats.get("hvp_calls", 0) or 0)
            if best_for_candidate is not None:
                pool.append(best_for_candidate)
                if (
                    best_for_candidate["residual_ratio"] <= opts.elite_residual_ratio
                    and best_for_candidate["compat_eff"] <= opts.elite_compat_ratio
                    and best_for_candidate["line_search_j"] == 0
                ):
                    break
            if candidate_count >= opts.candidate_budget:
                break

        selected = select_best(pool)
        accept_quality = ""
        eg_stats: dict[str, Any] = {}
        event = "FAIL"
        selected_ratio = math.inf
        selected_name = ""
        selected_alpha: float | str = ""
        selected_j: int | str = ""
        selected_compat: float | str = ""
        selected_linear_eff: float | str = ""
        selected_mu: float | str = ""

        if should_accept_selected(selected, rk, params, opts):
            assert selected is not None
            trial = selected["trial"]
            w = np.asarray(trial["w"])
            lam = np.asarray(trial["lam"])
            selected_ratio = float(selected["residual_ratio"])
            selected_name = str(selected["candidate_name"])
            selected_alpha = float(selected["alpha"])
            selected_j = int(selected["line_search_j"])
            selected_compat = float(selected["compat_eff"])
            selected_linear_eff = float(selected["linear_eff"])
            selected_mu = float(selected["mu"])
            event = "LS_FIRST" if selected_j == 0 else "LS_BACKTRACK"
            accept_quality = "strong"
        else:
            w_eg, lam_eg, eg_stats = eg_fallback(problem, w, lam, rk, params, deadline)
            eg_r = problem.residual_norm(w_eg, lam_eg)
            if selected is not None and eg_r > float(selected["residual_norm"]):
                trial = selected["trial"]
                w = np.asarray(trial["w"])
                lam = np.asarray(trial["lam"])
                selected_ratio = float(selected["residual_ratio"])
                selected_name = str(selected["candidate_name"])
                selected_alpha = float(selected["alpha"])
                selected_j = int(selected["line_search_j"])
                selected_compat = float(selected["compat_eff"])
                selected_linear_eff = float(selected["linear_eff"])
                selected_mu = float(selected["mu"])
                event = "LS_WEAK_ACCEPT"
                accept_quality = "weak_after_eg_fail"
            else:
                w, lam = w_eg, lam_eg
                selected_ratio = eg_r / max(rk, 1e-300)
                event = "EG_FALLBACK"
                accept_quality = "eg_preferred"

        theta_k, theta_event = theta_from_selected_ratio(
            theta_k,
            selected_ratio,
            float(selected_alpha) if selected_alpha != "" else 0.0,
            params,
        )
        step_time = perf_counter() - step_start
        append_row(
            k,
            event,
            step_time,
            {
                "termination_reason": "",
                "candidate_count": candidate_count,
                "pool_size": len(pool),
                "selected_candidate": selected_name,
                "selected_alpha": selected_alpha,
                "selected_line_search_j": selected_j,
                "selected_residual_ratio": selected_ratio,
                "selected_compat_eff": selected_compat,
                "selected_linear_eff": selected_linear_eff,
                "selected_mu": selected_mu,
                "accept_quality": accept_quality,
                "theta_event": theta_event,
                "step_norm_w": float(np.linalg.norm(w - previous_w)),
                "step_norm_lambda": float(np.linalg.norm(lam - previous_lam)),
                "hvp_calls": hvp_calls_total,
                "eg_inner_iters": int(eg_stats.get("eg_inner_iters", 0) or 0),
                "eg_backtracks": int(eg_stats.get("eg_backtracks", 0) or 0),
                "eg_fallback_status": eg_stats.get("eg_fallback_status", ""),
                "eg_target_met": eg_stats.get("eg_target_met", ""),
                **dual_stats,
            },
        )
    else:
        append_row(params.max_outer, "FAIL", 0.0, {"termination_reason": "max_outer"})

    traces = pd.DataFrame(rows)
    traces.to_csv(raw_dir / "traces.csv", index=False)
    traces.to_csv(raw_dir / "traces_live.csv", index=False)

    final = traces.iloc[-1]
    summary = {
        "scenario": scenario,
        "success": bool((traces["event_type"] == "STOP").any()),
        "final_residual": float(final["residual_norm"]),
        "min_residual": float(pd.to_numeric(traces["residual_norm"], errors="coerce").min()),
        "final_r1": float(final["residual_r1_norm"]),
        "final_r2": float(final["residual_r2_norm"]),
        "final_event": final["event_type"],
        "termination_reason": final.get("termination_reason", ""),
        "outer_iterations": int(pd.to_numeric(traces["k"], errors="coerce").max()),
        "wall_time": float(perf_counter() - start_run),
        "event_counts": json.dumps(traces["event_type"].value_counts().to_dict(), sort_keys=True),
    }
    pd.DataFrame([summary]).to_csv(summary_dir / "summary.csv", index=False)
    (output_root / "run_config.json").write_text(
        json.dumps({"scenario": scenario, "options": opts.__dict__, "params": params.__dict__}, indent=2),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(traces["k"], traces["residual_norm"].clip(lower=1e-16), label="total")
    ax.plot(traces["k"], traces["residual_r1_norm"].clip(lower=1e-16), label="R1")
    ax.plot(traces["k"], traces["residual_r2_norm"].clip(lower=1e-16), label="R2")
    ax.axhline(params.tol, color="0.35", linestyle=":", linewidth=0.9)
    ax.set_yscale("log")
    ax.set_xlabel("Outer iteration")
    ax.set_ylabel("Residual")
    ax.grid(True, which="major", color="0.88", linewidth=0.6)
    ax.grid(True, which="minor", color="0.93", linewidth=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "convergence_split.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "convergence_split.pdf", bbox_inches="tight")
    plt.close(fig)
    print(pd.DataFrame([summary]).to_string(index=False))
    print(f"Output: {output_root}")
    flush_live(force=True)
    return traces


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="best_pool16_useful090")
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--max-outer", type=int, default=2000)
    parser.add_argument("--max-inner", type=int, default=20000)
    parser.add_argument("--candidate-budget", type=int, default=None)
    parser.add_argument("--ssn-useful-ratio", type=float, default=None)
    parser.add_argument("--output-tag", default="")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--flush-every", type=int, default=25)
    args = parser.parse_args()
    opts = SCENARIOS[args.scenario]
    if args.candidate_budget is not None:
        opts = replace(opts, candidate_budget=args.candidate_budget)
    if args.ssn_useful_ratio is not None:
        opts = replace(opts, ssn_useful_ratio=args.ssn_useful_ratio)
    params = stress_params(
        time_limit=args.time_limit,
        max_outer=args.max_outer,
        max_inner=args.max_inner,
    )
    run_name = args.output_tag.strip() or args.scenario
    output_root = Path(args.output_root) if args.output_root else Path(__file__).resolve().parent / "outputs" / run_name
    run_best_candidate_policy(output_root, opts, run_name, params, flush_every=args.flush_every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
