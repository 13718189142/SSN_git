"""Unconditional restored-SSN probe for the remaining hard cases.

This diagnostic intentionally bypasses compatibility, residual decrease tests,
line search, and EG fallback.  At each outer step it computes one regularized
SSN direction and applies the full restored step.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from full_exp_line.algorithms import (  # noqa: E402
    AlgorithmParams,
    _trial,
    candidate_projectors,
    compute_direction,
    direction_quality_rho,
    initial_theta,
    update_theta,
)
from full_exp_line.experiments import build_problem, default_specs  # noqa: E402


HARD_PROBLEMS = [
    "s1_neartie_seed72",
    "s1_neartie_seed73",
    "s1_restoration_stress_maxloss",
]


def run_unconditional_ssn(problem_id: str, params: AlgorithmParams) -> list[dict[str, object]]:
    specs = {spec.problem_id: spec for spec in default_specs("paper")}
    problem = build_problem(specs[problem_id])
    w = np.zeros(problem.d, dtype=float)
    lam = problem.restored_lambda(w, problem.sigma.copy()).value
    theta_k = initial_theta(params)
    rows: list[dict[str, object]] = []
    start = perf_counter()
    cumulative = 0.0

    for k in range(params.max_outer + 1):
        rk = problem.residual_norm(w, lam)
        row: dict[str, object] = {
            "problem_id": problem_id,
            "method": "pure_ssn_restored",
            "k": k,
            "cum_time_sec": cumulative,
            "residual_norm": rk,
            "objective": problem.objective(w),
            "event_type": "INIT" if k == 0 else "PURE_SSN_FULL",
            "theta_k": theta_k,
            "theta_next": theta_k,
            "theta_event": "THETA_UNCHANGED",
            "rho_k": "",
            "mu_k": "",
            "candidate_piece": "",
            "cg_iters": "",
            "cg_residual": "",
            "linear_residual_abs": "",
            "linear_forcing_bound": "",
            "linear_forcing_ratio": "",
            "linear_forcing_effective_bound": "",
            "linear_forcing_effective_ratio": "",
            "forcing_floor_active": "",
            "residual_ratio_trial": "",
            "compat_effective_ratio": "",
            "step_norm_w": "",
            "step_norm_lambda": "",
            "num_active_blocks": "",
            "min_sorted_u_gap": "",
            "termination_reason": "",
        }
        if rk <= params.tol:
            row["event_type"] = "STOP"
            row["termination_reason"] = "residual_tolerance"
            rows.append(row)
            break
        if k == params.max_outer:
            row["event_type"] = "FAIL"
            row["termination_reason"] = "max_outer"
            rows.append(row)
            break
        if params.time_limit > 0 and cumulative >= params.time_limit:
            row["event_type"] = "FAIL"
            row["termination_reason"] = "time_limit"
            rows.append(row)
            break

        step_start = perf_counter()
        accepted_direction = None
        accepted_name = ""
        for candidate_name, projector in candidate_projectors(problem, w, lam):
            direction = compute_direction(problem, w, lam, rk, params, projector, candidate_name, theta_k=theta_k)
            if direction.ok and math.isfinite(direction.linear_residual_abs):
                accepted_direction = direction
                accepted_name = candidate_name
                break
        if accepted_direction is None:
            row["event_type"] = "FAIL"
            row["termination_reason"] = "no_finite_direction"
            rows.append(row)
            break

        rho_k = direction_quality_rho(problem, w, lam, accepted_direction)
        theta_next, theta_event = update_theta(theta_k, float(rho_k), params)
        trial = _trial(problem, w, lam, accepted_direction, rk, 1.0, params, restore=True)
        w_next = trial["w"]
        lam_next = trial["lam"]
        if not math.isfinite(float(trial["residual_norm"])):
            row["event_type"] = "FAIL"
            row["termination_reason"] = "nonfinite_trial"
            rows.append(row)
            break

        step_time = perf_counter() - step_start
        cumulative = perf_counter() - start
        row.update(
            {
                "cum_time_sec": cumulative,
                "event_type": "PURE_SSN_FULL",
                "theta_next": theta_next,
                "theta_event": theta_event,
                "rho_k": rho_k,
                "mu_k": accepted_direction.mu,
                "candidate_piece": accepted_name,
                "cg_iters": accepted_direction.cg_iters,
                "cg_residual": accepted_direction.cg_residual,
                "linear_residual_abs": accepted_direction.linear_residual_abs,
                "linear_forcing_bound": accepted_direction.linear_forcing_bound,
                "linear_forcing_ratio": accepted_direction.linear_forcing_ratio,
                "linear_forcing_effective_bound": accepted_direction.linear_forcing_effective_bound,
                "linear_forcing_effective_ratio": accepted_direction.linear_forcing_effective_ratio,
                "forcing_floor_active": accepted_direction.forcing_floor_active,
                "residual_ratio_trial": trial["residual_ratio"],
                "compat_effective_ratio": trial["compat_effective_ratio"],
                "step_norm_w": float(np.linalg.norm(w_next - w)),
                "step_norm_lambda": float(np.linalg.norm(lam_next - lam)),
                "num_active_blocks": trial["num_active_blocks"],
                "min_sorted_u_gap": trial["min_sorted_u_gap"],
                "time_sec": step_time,
            }
        )
        rows.append(row)
        w = w_next
        lam = lam_next
        theta_k = float(theta_next)
    return rows


def main() -> int:
    output_root = Path("full_exp_line/pure_ssn_hard_cases_20260531")
    output_root.mkdir(parents=True, exist_ok=True)
    params = AlgorithmParams(
        max_outer=200,
        max_inner=0,
        time_limit=180.0,
        tol=1e-12,
        rho_E=0.5,
        rho_N=0.9,
        eta_N=1.0,
        forcing_abs_floor=1e-12,
        compat_abs_tol=1e-12,
    )
    all_rows: list[dict[str, object]] = []
    summary: list[dict[str, object]] = []
    for problem_id in HARD_PROBLEMS:
        print(f"RUN pure_ssn_restored {problem_id}", flush=True)
        rows = run_unconditional_ssn(problem_id, params)
        df = pd.DataFrame(rows)
        run_dir = output_root / "results" / "raw" / problem_id
        run_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(run_dir / f"{problem_id}_pure_ssn_restored.csv", index=False)
        all_rows.extend(rows)
        last = df.iloc[-1]
        summary.append(
            {
                "problem_id": problem_id,
                "method": "pure_ssn_restored",
                "success": bool(float(last["residual_norm"]) <= params.tol),
                "final_residual": float(last["residual_norm"]),
                "outer_rows": int(last["k"]),
                "total_time": float(last["cum_time_sec"]),
                "termination_reason": last.get("termination_reason", ""),
                "max_residual": float(df["residual_norm"].max()),
                "min_residual": float(df["residual_norm"].min()),
            }
        )

    traces = pd.DataFrame(all_rows)
    (output_root / "results" / "raw").mkdir(parents=True, exist_ok=True)
    traces.to_csv(output_root / "results" / "raw" / "traces.csv", index=False)
    summary_df = pd.DataFrame(summary)
    (output_root / "results" / "summary").mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_root / "results" / "summary" / "pure_ssn_summary.csv", index=False)
    (output_root / "run_config.json").write_text(
        json.dumps({"params": params.__dict__, "problems": HARD_PROBLEMS}, indent=2),
        encoding="utf-8",
    )

    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(HARD_PROBLEMS), 1, figsize=(8, 8), squeeze=False)
    for ax, problem_id in zip(axes.flat, HARD_PROBLEMS):
        g = traces[traces["problem_id"] == problem_id]
        ax.plot(g["k"], g["residual_norm"].clip(lower=1e-16), linewidth=1.7)
        ax.axhline(params.tol, color="0.35", linestyle=":", linewidth=1.0)
        ax.set_yscale("log")
        ax.set_title(problem_id)
        ax.set_xlabel("Outer iteration")
        ax.set_ylabel(r"$||R(z_k)||$")
        ax.grid(True, which="major", color="0.88")
    fig.tight_layout()
    fig.savefig(fig_dir / "pure_ssn_hard_cases_convergence.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "pure_ssn_hard_cases_convergence.pdf", bbox_inches="tight")
    plt.close(fig)

    print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
