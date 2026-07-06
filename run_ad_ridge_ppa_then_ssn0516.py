"""Run ad ridge with SSN+PPA switch, then continue from that state by SSN_0516 bare."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PACKAGE_PARENT = ROOT.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from full_exp_line.algorithms import AlgorithmParams, run_method
from full_exp_line.run_absfloor_bare_compare import import_ssn0516, make_ssn0516_objective
from full_exp_line.run_ad_ridge_algorithm_compare import (
    add_tail_diagnostics,
    make_base_params_local,
    make_ridge_ad_case,
    params_for_switch_profile,
)
from full_exp_line.run_realdata_algorithm_compare import make_problem, safe_name


def write_csv_union(path: Path, rows: list[dict[str, object]]) -> None:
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


def num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def minimal_row(problem, method: str, k: int, event: str, w: np.ndarray, lam: np.ndarray, step_time: float, cumulative: float, params: AlgorithmParams) -> dict[str, object]:
    return {
        "problem_id": problem.problem_id,
        "seed": problem.seed,
        "method": method,
        "k": int(k),
        "event_type": event,
        "residual_norm": float(problem.residual_norm(w, lam)),
        "objective": float(problem.objective(w)) if np.all(np.isfinite(w)) and np.all(np.isfinite(lam)) else math.inf,
        "step_time_sec": float(step_time),
        "cum_time_sec": float(cumulative),
        "termination_reason": "",
        "tol": float(params.tol),
    }


def run_ssn0516_from_state(
    problem,
    params: AlgorithmParams,
    initial_w: np.ndarray,
    initial_lam: np.ndarray,
    min_order_drop_window: float = 0.0,
    min_order_drop_factor: float = 0.1,
) -> list[dict[str, object]]:
    torch, SemiSmoothNewton, SsnObjective = import_ssn0516()
    obj = make_ssn0516_objective(problem, torch, SsnObjective)
    method = "ssn0516_bare_from_ppa"
    w0 = torch.from_numpy(np.asarray(initial_w, dtype=float).copy()).to(dtype=torch.float64)
    lam0 = torch.from_numpy(np.asarray(initial_lam, dtype=float).copy()).to(dtype=torch.float64)
    ssn = SemiSmoothNewton(obj, mu=0.0, tol=float(params.tol), max_iter=int(params.max_outer))
    ssn.linesearch = False
    ssn.safeguard = False
    ssn.projection = False
    ssn.start(w0, lam0)

    def current_state() -> tuple[np.ndarray, np.ndarray, float, float, bool, str]:
        try:
            w_np = ssn.w.detach().cpu().numpy().copy()
            lam_np = ssn.lam.detach().cpu().numpy().copy()
            residual = float(problem.residual_norm(w_np, lam_np))
            native = float(obj.get_res_value(ssn.w, ssn.lam))
            finite = bool(np.all(np.isfinite(w_np)) and np.all(np.isfinite(lam_np)) and math.isfinite(residual))
            return w_np, lam_np, residual, native, finite, ""
        except Exception as exc:
            return np.zeros(problem.d), np.zeros(problem.n), math.inf, math.inf, False, repr(exc)

    w_np, lam_np, residual, native_residual, finite, error = current_state()
    row0 = minimal_row(problem, method, -1, "INIT", w_np, lam_np, 0.0, 0.0, params)
    row0.update({"best_residual_so_far": residual, "native_residual": native_residual, "mu_k": float(ssn.mu), "error": error})
    rows = [row0]
    best = float(residual)
    phase2_start_residual = float(residual)
    min_order_drop_threshold = float(min_order_drop_factor) * max(phase2_start_residual, 1e-300)
    cumulative = 0.0
    deadline = perf_counter() + float(params.time_limit) if params.time_limit and params.time_limit > 0 else None
    stopped = False

    for k in range(int(params.max_outer)):
        w_np, lam_np, rk, native_residual, finite, error = current_state()
        if rk <= params.tol:
            row = minimal_row(problem, method, k, "STOP", w_np, lam_np, 0.0, cumulative, params)
            row.update({"best_residual_so_far": min(best, rk), "native_residual": native_residual, "mu_k": float(ssn.mu), "termination_reason": "residual_tolerance", "error": error})
            rows.append(row)
            stopped = True
            break
        if not finite:
            row = minimal_row(problem, method, k, "FAIL", w_np, lam_np, 0.0, cumulative, params)
            row.update({"best_residual_so_far": best, "native_residual": native_residual, "mu_k": float(ssn.mu), "termination_reason": "nonfinite_or_error", "error": error})
            rows.append(row)
            stopped = True
            break
        if deadline is not None and perf_counter() >= deadline:
            row = minimal_row(problem, method, k, "FAIL", w_np, lam_np, 0.0, cumulative, params)
            row.update({"best_residual_so_far": min(best, rk), "native_residual": native_residual, "mu_k": float(ssn.mu), "termination_reason": "time_limit", "error": error})
            rows.append(row)
            stopped = True
            break
        if (
            min_order_drop_window > 0.0
            and cumulative >= float(min_order_drop_window)
            and best > min_order_drop_threshold
        ):
            row = minimal_row(problem, method, k, "FAIL", w_np, lam_np, 0.0, cumulative, params)
            row.update(
                {
                    "best_residual_so_far": best,
                    "native_residual": native_residual,
                    "mu_k": float(ssn.mu),
                    "termination_reason": "phase2_no_order_drop",
                    "phase2_start_residual": phase2_start_residual,
                    "phase2_min_order_drop_threshold": min_order_drop_threshold,
                    "phase2_min_order_drop_window": float(min_order_drop_window),
                    "error": error,
                }
            )
            rows.append(row)
            stopped = True
            break
        prev_w = w_np.copy()
        prev_lam = lam_np.copy()
        start = perf_counter()
        try:
            ssn.step()
        except Exception as exc:
            step_time = perf_counter() - start
            cumulative += step_time
            row = minimal_row(problem, method, k, "FAIL", w_np, lam_np, step_time, cumulative, params)
            row.update({"best_residual_so_far": best, "native_residual": native_residual, "mu_k": float(ssn.mu), "termination_reason": "step_error", "error": repr(exc)})
            rows.append(row)
            stopped = True
            break
        step_time = perf_counter() - start
        cumulative += step_time
        w_next, lam_next, r_next, native_next, finite_next, error_next = current_state()
        best = min(best, float(r_next))
        row = minimal_row(problem, method, k, "SSN_FULL" if finite_next else "FAIL", w_next, lam_next, step_time, cumulative, params)
        row.update(
            {
                "best_residual_so_far": best,
                "native_residual": native_next,
                "mu_k": float(ssn.mu),
                "residual_ratio_after_step": float(r_next) / max(float(rk), 1e-300),
                "step_norm_w": float(np.linalg.norm(w_next - prev_w)) if finite_next else math.nan,
                "step_norm_lambda": float(np.linalg.norm(lam_next - prev_lam)) if finite_next else math.nan,
                "termination_reason": "" if finite_next else "nonfinite_or_error",
                "error": error_next,
            }
        )
        rows.append(row)
        if not finite_next:
            stopped = True
            break
    if not stopped:
        w_np, lam_np, rk, native_residual, finite, error = current_state()
        row = minimal_row(problem, method, int(params.max_outer), "FAIL", w_np, lam_np, 0.0, cumulative, params)
        row.update({"best_residual_so_far": min(best, rk), "native_residual": native_residual, "mu_k": float(ssn.mu), "termination_reason": "max_outer", "error": error})
        rows.append(row)
    return rows


def phase_frame(rows: list[dict[str, object]], phase: str, time_offset: float, k_offset: int) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["phase"] = phase
    frame["phase_k"] = frame["k"]
    frame["global_k"] = np.arange(k_offset, k_offset + len(frame), dtype=int)
    frame["phase_cum_time_sec"] = num(frame["cum_time_sec"])
    frame["cum_time_sec"] = frame["phase_cum_time_sec"] + float(time_offset)
    frame["k"] = frame["global_k"]
    return add_tail_diagnostics(frame)


def summarize(frame: pd.DataFrame, tol: float) -> dict[str, object]:
    residual = num(frame["residual_norm"]).replace([np.inf, -np.inf], np.nan)
    times = num(frame["cum_time_sec"]).replace([np.inf, -np.inf], np.nan)
    best = float(residual.min()) if residual.notna().any() else math.nan
    final = float(residual.dropna().iloc[-1]) if residual.notna().any() else math.nan
    reached = frame[residual <= tol]
    events = frame["event_type"].astype(str).value_counts() if "event_type" in frame else pd.Series(dtype=int)
    ppa_phase = frame[frame["phase"] == "ssn_ppa_switch"]
    ssn_phase = frame[frame["phase"] == "ssn0516_bare"]
    terms = frame["termination_reason"].astype(str) if "termination_reason" in frame else pd.Series(dtype=str)
    terms = terms[(terms != "") & (terms.str.lower() != "nan")]
    return {
        "success": bool(best <= tol) if math.isfinite(best) else False,
        "initial_residual": float(residual.dropna().iloc[0]) if residual.notna().any() else math.nan,
        "final_residual": final,
        "best_residual": best,
        "time_to_tol": math.nan if reached.empty else float(num(reached["cum_time_sec"]).iloc[0]),
        "trace_time": float(times.max()) if times.notna().any() else math.nan,
        "termination_reason": str(terms.iloc[-1]) if not terms.empty else "",
        "phase1_final_residual": float(num(ppa_phase["residual_norm"]).dropna().iloc[-1]) if not ppa_phase.empty else math.nan,
        "phase1_best_residual": float(num(ppa_phase["residual_norm"]).min()) if not ppa_phase.empty else math.nan,
        "phase2_final_residual": float(num(ssn_phase["residual_norm"]).dropna().iloc[-1]) if not ssn_phase.empty else math.nan,
        "phase2_best_residual": float(num(ssn_phase["residual_norm"]).min()) if not ssn_phase.empty else math.nan,
        "accepted_ssn_phase1": int(((frame["phase"] == "ssn_ppa_switch") & frame["event_type"].astype(str).eq("SSN_FULL")).sum()),
        "accepted_ppa_phase1": int(((frame["phase"] == "ssn_ppa_switch") & frame["event_type"].astype(str).eq("PPA_FALLBACK")).sum()),
        "accepted_ssn0516_phase2": int(((frame["phase"] == "ssn0516_bare") & frame["event_type"].astype(str).eq("SSN_FULL")).sum()),
        "fail_steps": int(events.get("FAIL", 0)),
    }


def make_plot(output_root: Path, frame: pd.DataFrame, tol: float, switch_time: float, ridge: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=180)
    colors = {"ssn_ppa_switch": "#72b7b2", "ssn0516_bare": "#009e73"}
    labels = {"ssn_ppa_switch": "SSN+PPA switch", "ssn0516_bare": "SSN_0516 bare from PPA state"}
    for phase, group in frame.groupby("phase", sort=False):
        group = group.sort_values(["cum_time_sec", "k"], kind="stable")
        ax.plot(num(group["cum_time_sec"]), np.maximum(num(group["residual_norm"]), np.finfo(float).tiny), color=colors.get(str(phase)), label=labels.get(str(phase), str(phase)), linewidth=1.8)
        ssn = group[group["event_type"].astype(str).eq("SSN_FULL")]
        if not ssn.empty:
            ax.scatter(num(ssn["cum_time_sec"]), num(ssn["residual_norm"]), marker="x", s=42, color="black", zorder=7)
    ax.axvline(float(switch_time), color="#333333", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axhline(float(tol), color="#555555", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("time (seconds)")
    ax.set_ylabel("residual R")
    ridge_label = "no ridge" if float(ridge) == 0.0 else f"ridge={float(ridge):.3g}"
    ax.set_title(f"ad {ridge_label}: SSN+PPA to SSN_0516 bare")
    ax.grid(True, which="both", linestyle=":", linewidth=0.65, alpha=0.55)
    ax.legend(fontsize=8.2, loc="best", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(fig_dir / "ad_ridge_ppa_then_ssn0516_r_vs_time.png", bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs") / "ad_ridge_ppa_then_ssn0516")
    parser.add_argument("--ridge", type=float, default=1e-5)
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--transition-tol", type=float, default=1e-8)
    parser.add_argument("--phase1-time-limit", type=float, default=300.0)
    parser.add_argument("--total-time-limit", type=float, default=1800.0)
    parser.add_argument("--max-outer", type=int, default=50000000)
    parser.add_argument("--max-inner", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rho-e", type=float, default=0.5)
    parser.add_argument("--rho-n", type=float, default=0.9)
    parser.add_argument("--c-pi", type=float, default=10.0)
    parser.add_argument("--cg-rtol", type=float, default=1e-11)
    parser.add_argument("--cg-atol", type=float, default=1e-13)
    parser.add_argument("--forcing-abs-floor", type=float, default=1e-12)
    parser.add_argument("--projector-tol", type=float, default=1e-10)
    parser.add_argument("--max-projector-candidates", type=int, default=128)
    parser.add_argument("--ppa-c", type=float, default=0.01)
    parser.add_argument("--ppa-target-rel", type=float, default=0.5)
    parser.add_argument("--ppa-target-summable-eps0", type=float, default=1.0)
    parser.add_argument("--ppa-target-summable-delta", type=float, default=0.1)
    parser.add_argument("--ppa-max-inner-iters", type=int, default=40)
    parser.add_argument("--ppa-cg-rtol", type=float, default=1e-10)
    parser.add_argument("--ppa-cg-atol", type=float, default=1e-13)
    parser.add_argument("--ppa-retry-max-attempts", type=int, default=8)
    parser.add_argument("--ppa-retry-gamma-mu", type=float, default=2.0)
    parser.add_argument("--ppa-retry-inner-growth", type=float, default=2.0)
    parser.add_argument("--ppa-retry-mu-cap", type=float, default=0.002)
    parser.add_argument("--ppa-retry-robust-phase", action="store_true", default=True)
    parser.add_argument("--ppa-no-robust-phase", dest="ppa_retry_robust_phase", action="store_false")
    parser.add_argument("--ppa-robust-maxiter", type=int, default=100)
    parser.add_argument("--ppa-repair-steps", type=int, default=1000)
    parser.add_argument("--phase2-min-order-drop-window", type=float, default=0.0)
    parser.add_argument("--phase2-min-order-drop-factor", type=float, default=0.1)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    # Reuse the ridge comparison parameter builder; it expects a single
    # time_limit field, while this driver splits the budget by phase.
    args.time_limit = float(args.total_time_limit)
    output_root = args.output_root.resolve()
    (output_root / "results" / "raw").mkdir(parents=True, exist_ok=True)
    (output_root / "results" / "summary").mkdir(parents=True, exist_ok=True)
    case = make_ridge_ad_case(int(args.seed), float(args.ridge))
    problem = make_problem(case)
    base_params = make_base_params_local(args)
    ppa_params = params_for_switch_profile(base_params)
    ppa_params = ppa_params.__class__(**{**ppa_params.__dict__, "tol": float(args.transition_tol), "time_limit": float(args.phase1_time_limit), "max_outer": int(args.max_outer), "max_inner": int(args.max_inner)})
    phase1_state: dict[str, np.ndarray] = {}
    start = perf_counter()
    phase1_rows = run_method(problem, "hybrid_ppa_repair", ppa_params, final_state=phase1_state)
    phase1 = phase_frame(phase1_rows, "ssn_ppa_switch", 0.0, 0)
    phase1_time = float(num(phase1["cum_time_sec"]).dropna().max()) if not phase1.empty else 0.0
    phase1_final = float(num(phase1["residual_norm"]).dropna().iloc[-1])
    remaining = max(1.0, float(args.total_time_limit) - phase1_time)
    ssn_params = ppa_params.__class__(**{**base_params.__dict__, "tol": float(args.tol), "time_limit": remaining, "max_outer": int(args.max_outer), "max_inner": int(args.max_inner)})
    phase2_rows = run_ssn0516_from_state(
        problem,
        ssn_params,
        phase1_state["w"],
        phase1_state["lam"],
        min_order_drop_window=float(args.phase2_min_order_drop_window),
        min_order_drop_factor=float(args.phase2_min_order_drop_factor),
    )
    phase2 = phase_frame(phase2_rows, "ssn0516_bare", phase1_time, len(phase1))
    frame = pd.concat([phase1, phase2], ignore_index=True, sort=False)
    run_id = f"{safe_name(case.case_id)}__ssn_ppa_then_ssn0516"
    frame["run_id"] = run_id
    frame["case_id"] = case.case_id
    frame["ridge_l2"] = float(case.l2_reg)
    raw_path = output_root / "results" / "raw" / "ad_ridge_ppa_then_ssn0516.csv"
    frame["raw_path"] = str(raw_path)
    frame.to_csv(raw_path, index=False)
    summary = summarize(frame, float(args.tol))
    summary.update(
        {
            "run_id": run_id,
            "case_id": case.case_id,
            "ridge_l2": float(case.l2_reg),
            "transition_tol": float(args.transition_tol),
            "phase1_time_limit": float(args.phase1_time_limit),
            "phase1_actual_time": phase1_time,
            "phase1_final_residual_before_switch": phase1_final,
            "wall_seconds": perf_counter() - start,
            "raw_path": str(raw_path),
        }
    )
    summary_path = output_root / "results" / "summary" / "ad_ridge_ppa_then_ssn0516_summary.csv"
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    compact_cols = [col for col in ["run_id", "case_id", "ridge_l2", "phase", "phase_k", "k", "event_type", "residual_norm", "cum_time_sec", "phase_cum_time_sec", "best_residual_so_far", "q_ratio", "C_quadratic_ratio", "termination_reason", "ppa_mu", "ppa_residual", "ppa_target", "ppa_inner_iters", "ppa_retry_attempts", "ppa_retry_status", "native_residual", "mu_k", "phase2_start_residual", "phase2_min_order_drop_threshold", "phase2_min_order_drop_window", "error"] if col in frame.columns]
    frame[compact_cols].to_csv(output_root / "results" / "summary" / "ad_ridge_ppa_then_ssn0516_trace_compact.csv", index=False)
    make_plot(output_root, frame, float(args.tol), phase1_time, float(args.ridge))
    manifest = {
        "elapsed_seconds": perf_counter() - start,
        "output_root": str(output_root),
        "summary_path": str(summary_path),
        "figure": str(output_root / "figures" / "ad_ridge_ppa_then_ssn0516_r_vs_time.png"),
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    print(pd.DataFrame([summary]).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
