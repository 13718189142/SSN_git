"""Compare three algorithms on the ad notebook case with a small ridge term."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields, replace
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

from full_exp_line.algorithms import (
    AlgorithmParams,
    ppa_fallback_inner,
    ppa_fallback_lbfgs,
    ppa_mu,
    ppa_retry_attempt_params,
    ppa_target_practical,
    run_method,
)
from full_exp_line.run_ad_ppa_mu_compare import (
    PROFILES as PPA_PROFILES,
    add_tail_diagnostics,
    make_ad_case,
)
from full_exp_line.run_readme_algorithm_compare import summarize
from full_exp_line.run_realdata_algorithm_compare import make_problem, safe_name


SWITCH_PROFILE = next(profile for profile in PPA_PROFILES if str(profile["key"]) == "switch_1e-4_mu0p005_c100")

ALGORITHMS = (
    {"key": "ssn_ppa_switch", "method": "hybrid_ppa_repair", "label": "SSN+PPA switch"},
    {"key": "ssn_eg", "method": "hybrid_full", "label": "SSN+EG"},
    {"key": "ppa_only_switch", "method": "ppa_only", "label": "PPA-only switch"},
)

COLORS = {
    "SSN+PPA switch": "#72b7b2",
    "SSN+EG": "#54a24b",
    "PPA-only switch": "#e45756",
}


def num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def make_ridge_ad_case(seed: int, ridge: float):
    case = make_ad_case(seed=seed)
    ridge_tag = f"{ridge:.0e}".replace("+", "").replace("-", "m")
    return replace(
        case,
        case_id=f"notebook_ad_superquantile_q0p5_bce_l2_{ridge_tag}",
        l2_reg=float(ridge),
        origin=f"{case.origin}; ridge l2_reg={ridge:g}",
    )


def make_compatible_params(**kwargs: object) -> AlgorithmParams:
    allowed = {field.name for field in fields(AlgorithmParams)}
    return AlgorithmParams(**{key: value for key, value in kwargs.items() if key in allowed})


def replace_compatible(params: AlgorithmParams, **kwargs: object) -> AlgorithmParams:
    allowed = {field.name for field in fields(AlgorithmParams)}
    return replace(params, **{key: value for key, value in kwargs.items() if key in allowed})


def make_base_params_local(args: argparse.Namespace) -> AlgorithmParams:
    return make_compatible_params(
        max_outer=args.max_outer,
        max_inner=args.max_inner,
        time_limit=args.time_limit,
        tol=args.tol,
        secondary_tol=args.tol,
        rho_E=args.rho_e,
        rho_N=args.rho_n,
        c_pi=args.c_pi,
        cg_rtol=args.cg_rtol,
        cg_atol=args.cg_atol,
        forcing_abs_floor=args.forcing_abs_floor,
        projector_tol=args.projector_tol,
        max_projector_candidates=args.max_projector_candidates,
        use_ssn0516_mu=True,
        ppa_beta=0.0,
        ppa_kappa1=0.002,
        ppa_c=args.ppa_c,
        ppa_target_rel=args.ppa_target_rel,
        ppa_target_quad=None,
        ppa_target_summable_eps0=args.ppa_target_summable_eps0,
        ppa_target_summable_delta=args.ppa_target_summable_delta,
        ppa_mu_use_fallback_count=True,
        ppa_reject_failed_certificate=True,
        ppa_envelope_window=0,
        ppa_envelope_xi0=0.0,
        ppa_envelope_delta=0.1,
        ppa_envelope_eps0=0.0,
        ppa_max_inner_iters=args.ppa_max_inner_iters,
        ppa_cg_rtol=args.ppa_cg_rtol,
        ppa_cg_atol=args.ppa_cg_atol,
        ppa_retry_max_attempts=args.ppa_retry_max_attempts,
        ppa_retry_gamma_mu=args.ppa_retry_gamma_mu,
        ppa_retry_inner_growth=args.ppa_retry_inner_growth,
        ppa_retry_mu_cap=args.ppa_retry_mu_cap,
        ppa_retry_exhausted_to_eg=False,
        ppa_retry_fixed_target=True,
        ppa_inner_abs_floor=1e-12,
        ppa_retry_robust_phase=args.ppa_retry_robust_phase,
        ppa_robust_maxiter=args.ppa_robust_maxiter,
        ppa_repair_steps=args.ppa_repair_steps,
    )


def params_for_switch_profile(base: AlgorithmParams) -> AlgorithmParams:
    profile = SWITCH_PROFILE
    return replace_compatible(
        base,
        ppa_mu_mode=str(profile["mu_mode"]),
        ppa_mu_base=float(profile["mu_base"]),
        ppa_mu_c=float(profile["c_mu"]),
        ppa_mu_floor=float(profile["mu_floor"]),
        ppa_mu_switch=None if profile["r_switch"] is None else float(profile["r_switch"]),
        ppa_target_quad=None if profile["theta_q"] is None else float(profile["theta_q"]),
        ppa_inner_abs_floor=float(profile["eta_floor"]),
        ppa_retry_mu_cap=None if profile.get("retry_mu_cap") is None else float(profile["retry_mu_cap"]),
    )


def algorithm_params(base: AlgorithmParams, method: str) -> AlgorithmParams:
    if method in {"hybrid_ppa_repair", "ppa_only"}:
        return params_for_switch_profile(base)
    return base


def ppa_mu_compat(k: int, params: AlgorithmParams, rk: float) -> float:
    try:
        return float(ppa_mu(k, params, rk))
    except TypeError:
        return float(ppa_mu(k, params))


def ppa_retry_attempt_params_compat(params: AlgorithmParams, ppa_index: int, retry_attempt: int, rk: float) -> AlgorithmParams:
    try:
        return ppa_retry_attempt_params(params, ppa_index, retry_attempt, rk)
    except TypeError:
        return ppa_retry_attempt_params(params, ppa_index, retry_attempt)


def minimal_row(problem, method: str, k: int, event: str, w: np.ndarray, lam: np.ndarray, step_time: float, cumulative: float) -> dict[str, object]:
    return {
        "problem_id": problem.problem_id,
        "seed": problem.seed,
        "method": method,
        "k": int(k),
        "event_type": event,
        "residual_norm": float(problem.residual_norm(w, lam)),
        "objective": float(problem.objective(w)),
        "step_time_sec": float(step_time),
        "cum_time_sec": float(cumulative),
        "termination_reason": "",
    }


def run_ppa_only_switch(problem, params: AlgorithmParams) -> list[dict[str, object]]:
    method = "ppa_only"
    w = np.zeros(problem.d, dtype=float)
    lam = problem.restored_lambda(w, problem.sigma.copy()).value
    rows = [minimal_row(problem, method, -1, "INIT", w, lam, 0.0, 0.0)]
    rows[-1]["best_residual_so_far"] = rows[-1]["residual_norm"]
    cumulative = 0.0
    best_residual = float(rows[-1]["residual_norm"])
    deadline = perf_counter() + float(params.time_limit) if params.time_limit and params.time_limit > 0 else None
    ppa_count = 0
    for k in range(int(params.max_outer)):
        rk = float(problem.residual_norm(w, lam))
        if rk <= float(params.tol):
            row = minimal_row(problem, method, k, "STOP", w, lam, 0.0, cumulative)
            row["termination_reason"] = "residual_tolerance"
            row["best_residual_so_far"] = min(best_residual, rk)
            rows.append(row)
            break
        if deadline is not None and perf_counter() >= deadline:
            row = minimal_row(problem, method, k, "FAIL", w, lam, 0.0, cumulative)
            row["termination_reason"] = "time_limit"
            row["best_residual_so_far"] = min(best_residual, rk)
            rows.append(row)
            break

        start = perf_counter()
        ppa_index = ppa_count if bool(getattr(params, "ppa_mu_use_fallback_count", True)) else k
        retry_max = max(1, int(getattr(params, "ppa_retry_max_attempts", 1)))
        fixed_target = None
        if bool(getattr(params, "ppa_retry_fixed_target", False)):
            fixed_target = ppa_target_practical(ppa_mu_compat(ppa_index, params, rk), rk, params, ppa_index)
        accepted = False
        final_attempt = None
        reject_reason = ""
        attempts_used = 0
        inner_total = 0
        cg_total = 0
        for retry_attempt in range(retry_max):
            attempts_used = retry_attempt + 1
            attempt_params = ppa_retry_attempt_params_compat(params, ppa_index, retry_attempt, rk) if retry_max > 1 else params
            attempt = ppa_fallback_inner(problem, w, lam, ppa_index, attempt_params, rk, target_override=fixed_target)
            inner_total += int(getattr(attempt, "inner_iters", 0))
            cg_total += int(getattr(attempt, "cg_iters_total", 0))
            if bool(getattr(params, "ppa_retry_robust_phase", False)) and not bool(getattr(attempt, "accepted", False)):
                robust = ppa_fallback_lbfgs(
                    problem,
                    w,
                    lam,
                    ppa_index,
                    attempt_params,
                    rk,
                    target_override=fixed_target,
                    initial_w=attempt.w,
                )
                inner_total += int(getattr(robust, "inner_iters", 0))
                cg_total += int(getattr(robust, "cg_iters_total", 0))
                attempt = robust
            final_attempt = attempt
            if bool(getattr(attempt, "accepted", False)):
                accepted = True
                break
            reject_reason = "ppa_certificate_failed"
            if deadline is not None and perf_counter() >= deadline:
                reject_reason = "ppa_retry_time_limit"
                break
        step_time = perf_counter() - start
        cumulative += step_time
        if accepted and final_attempt is not None:
            w = np.asarray(final_attempt.w, dtype=float)
            lam = np.asarray(final_attempt.lam, dtype=float)
            event = "PPA_FALLBACK"
        else:
            event = "FAIL"
        r_next = float(problem.residual_norm(w, lam))
        best_residual = min(best_residual, r_next)
        row = minimal_row(problem, method, k, event, w, lam, step_time, cumulative)
        row.update(
            {
                "best_residual_so_far": best_residual,
                "ppa_mu": getattr(final_attempt, "mu", "") if final_attempt is not None else "",
                "ppa_residual": getattr(final_attempt, "ppa_residual", "") if final_attempt is not None else "",
                "ppa_target": getattr(final_attempt, "target", fixed_target if fixed_target is not None else ""),
                "ppa_inner_iters": inner_total,
                "ppa_cg_iters_total": cg_total,
                "accepted_ppa_tolerance": bool(getattr(final_attempt, "accepted", False)) if final_attempt is not None else False,
                "ppa_retry_attempts": attempts_used,
                "ppa_retry_status": "accepted" if accepted else "exhausted",
                "ppa_retry_final_reject_reason": "" if accepted else reject_reason,
            }
        )
        rows.append(row)
        ppa_count += 1
        if event == "FAIL" or not math.isfinite(r_next):
            if row.get("termination_reason", "") == "":
                row["termination_reason"] = reject_reason or "ppa_failed"
            break
    else:
        row = minimal_row(problem, method, int(params.max_outer), "FAIL", w, lam, 0.0, cumulative)
        row["termination_reason"] = "max_outer"
        row["best_residual_so_far"] = best_residual
        rows.append(row)
    return rows


def enrich(frame: pd.DataFrame, case, alg: dict[str, str], run_id: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["run_id"] = run_id
    frame["case_id"] = case.case_id
    frame["case_source"] = "notebook_realdata_ridge"
    frame["case_n"] = int(case.X_train.shape[0])
    frame["case_d"] = int(case.X_train.shape[1])
    frame["case_seed"] = 17
    frame["case_origin"] = case.origin
    frame["ridge_l2"] = float(case.l2_reg)
    frame["algorithm_key"] = alg["key"]
    frame["algorithm_label"] = alg["label"]
    return add_tail_diagnostics(frame)


def summarize_with_counts(frame: pd.DataFrame, tol: float) -> dict[str, object]:
    summary = summarize(frame, tol)
    events = frame["event_type"].astype(str).value_counts() if "event_type" in frame else pd.Series(dtype=int)
    ridge = num(frame["ridge_l2"]).dropna() if "ridge_l2" in frame else pd.Series(dtype=float)
    summary.update(
        {
            "ridge_l2": float(ridge.iloc[0]) if not ridge.empty else math.nan,
            "accepted_ssn_steps": int(events.get("SSN_FULL", 0) + events.get("LS_FIRST", 0) + events.get("LS_BACKTRACK", 0)),
            "accepted_eg_steps": int(events.get("EG_FALLBACK", 0) + events.get("STAGNATION_EG_OVERRIDE", 0)),
            "accepted_ppa_steps": int(events.get("PPA_FALLBACK", 0)),
            "fail_steps": int(events.get("FAIL", 0)),
        }
    )
    return summary


def run_one(task: dict[str, object]) -> dict[str, object]:
    case = task["case"]
    alg = task["algorithm"]
    output_root = Path(str(task["output_root"]))
    params = algorithm_params(AlgorithmParams(**task["base_params"]), str(alg["method"]))
    problem = make_problem(case)
    run_id = f"{safe_name(case.case_id)}__{safe_name(str(alg['key']))}"
    start = perf_counter()
    if str(alg["method"]) == "ppa_only":
        rows = run_ppa_only_switch(problem, params)
    else:
        rows = run_method(problem, str(alg["method"]), params)
    wall_seconds = perf_counter() - start
    frame = enrich(pd.DataFrame(rows), case, alg, run_id)
    raw_dir = output_root / "results" / "raw" / safe_name(case.case_id)
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{safe_name(str(alg['key']))}.csv"
    frame["raw_path"] = str(raw_path)
    frame.to_csv(raw_path, index=False)
    summary = summarize_with_counts(frame, float(task["tol"]))
    summary["ridge_l2"] = float(case.l2_reg)
    summary["wall_seconds"] = wall_seconds
    summary["raw_path"] = str(raw_path)
    return summary


def make_plots(output_root: Path, traces: pd.DataFrame, summary: pd.DataFrame, tol: float) -> None:
    if traces.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=180)
    for alg in ALGORITHMS:
        label = str(alg["label"])
        group = traces[traces["algorithm_label"] == label].sort_values(["cum_time_sec", "k"], kind="stable")
        if group.empty:
            continue
        ax.plot(
            num(group["cum_time_sec"]),
            np.maximum(num(group["residual_norm"]), np.finfo(float).tiny),
            label=label,
            color=COLORS.get(label),
            linewidth=1.8,
        )
        ssn = group[group["event_type"].astype(str).isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK"])]
        if not ssn.empty:
            ax.scatter(num(ssn["cum_time_sec"]), num(ssn["residual_norm"]), marker="x", s=44, color="black", zorder=7)
    ax.axhline(tol, color="#555555", linestyle="--", linewidth=0.9, alpha=0.65)
    ax.set_yscale("log")
    ax.set_xlabel("time (seconds)")
    ax.set_ylabel("residual R")
    ridge = float(summary["ridge_l2"].dropna().iloc[0]) if "ridge_l2" in summary and not summary.empty else math.nan
    ax.set_title(f"ad with ridge={ridge:g}: SSN+PPA switch vs SSN+EG vs PPA-only")
    ax.grid(True, which="both", linestyle=":", linewidth=0.65, alpha=0.55)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker="x", color="black", lw=0, markersize=6))
    labels.append("accepted SSN")
    ax.legend(handles, labels, fontsize=8.2, loc="best", frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(fig_dir / "ad_ridge_algorithms_r_vs_time.png", bbox_inches="tight")
    plt.close(fig)

    board = summary.sort_values("best_residual", kind="stable")
    fig, ax = plt.subplots(figsize=(7.6, 3.7), dpi=180)
    ax.barh(
        board["algorithm_label"],
        board["best_residual"].astype(float),
        color=[COLORS.get(str(label), "#777777") for label in board["algorithm_label"]],
    )
    ax.set_xscale("log")
    ax.axvline(tol, color="#555555", linestyle="--", linewidth=0.9, alpha=0.65)
    ax.set_xlabel("best residual")
    ax.set_title("Best residual")
    ax.grid(True, axis="x", which="both", linestyle=":", linewidth=0.65, alpha=0.55)
    fig.tight_layout()
    fig.savefig(fig_dir / "ad_ridge_algorithms_best_residual.png", bbox_inches="tight")
    plt.close(fig)


def collect(output_root: Path, tol: float, start: float) -> dict[str, object]:
    frames = []
    for path in (output_root / "results" / "raw").glob("*/*.csv"):
        frames.append(pd.read_csv(path, low_memory=False))
    traces = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    summary_rows = []
    if not traces.empty:
        for _, group in traces.groupby(["case_id", "algorithm_key"], sort=False):
            summary = summarize_with_counts(group, tol)
            summary.update({"raw_path": str(group["raw_path"].iloc[0]) if "raw_path" in group else ""})
            summary_rows.append(summary)
    summary = pd.DataFrame(summary_rows).sort_values("best_residual", kind="stable") if summary_rows else pd.DataFrame()
    summary_dir = output_root / "results" / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / "ad_ridge_algorithm_summary.csv"
    compact_path = summary_dir / "ad_ridge_algorithm_trace_compact.csv"
    summary.to_csv(summary_path, index=False)
    compact_cols = [
        col
        for col in [
            "run_id",
            "case_id",
            "ridge_l2",
            "algorithm_key",
            "algorithm_label",
            "method",
            "k",
            "event_type",
            "residual_norm",
            "cum_time_sec",
            "best_residual_so_far",
            "q_ratio",
            "C_quadratic_ratio",
            "full_trial_accepted",
            "compat_effective_ratio",
            "reject_reason_full",
            "termination_reason",
            "eg_inner_iters",
            "eg_fallback_status",
            "ppa_mu",
            "ppa_residual",
            "ppa_target",
            "ppa_inner_iters",
            "ppa_retry_attempts",
            "ppa_retry_status",
            "ppa_repair_active",
            "ppa_repair_remaining_before",
            "ppa_repair_remaining_after",
        ]
        if col in traces.columns
    ]
    traces[compact_cols].to_csv(compact_path, index=False) if not traces.empty else pd.DataFrame().to_csv(compact_path, index=False)
    make_plots(output_root, traces, summary, tol)
    manifest = {
        "elapsed_seconds": perf_counter() - start,
        "output_root": str(output_root),
        "runs": int(len(summary)),
        "successes": int(summary["success"].sum()) if "success" in summary else 0,
        "summary_path": str(summary_path),
        "compact_trace_path": str(compact_path),
        "figure": str(output_root / "figures" / "ad_ridge_algorithms_r_vs_time.png"),
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs") / "ad_ridge_algorithm_compare")
    parser.add_argument("--ridge", type=float, default=1e-5)
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--time-limit", type=float, default=1800.0)
    parser.add_argument("--max-outer", type=int, default=50000000)
    parser.add_argument("--max-inner", type=int, default=30000)
    parser.add_argument("--workers", type=int, default=3)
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
    parser.add_argument("--collect-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_root = args.output_root.resolve()
    (output_root / "results" / "raw").mkdir(parents=True, exist_ok=True)
    (output_root / "results" / "summary").mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    if args.collect_only:
        print(json.dumps(collect(output_root, float(args.tol), start), indent=2), flush=True)
        return 0

    case = make_ridge_ad_case(int(args.seed), float(args.ridge))
    base_params = make_base_params_local(args)
    config = {
        "script": Path(__file__).name,
        "case": {
            "case_id": case.case_id,
            "n_train": int(case.X_train.shape[0]),
            "d": int(case.X_train.shape[1]),
            "ridge_l2": float(case.l2_reg),
            "origin": case.origin,
        },
        "algorithms": list(ALGORITHMS),
        "ppa_switch_profile": SWITCH_PROFILE,
        "tol": args.tol,
        "time_limit": args.time_limit,
        "max_outer": args.max_outer,
        "max_inner": args.max_inner,
        "workers": args.workers,
        "base_params": base_params.__dict__,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    (output_root / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    tasks = [
        {
            "case": case,
            "algorithm": alg,
            "output_root": str(output_root),
            "tol": float(args.tol),
            "base_params": base_params.__dict__,
        }
        for alg in ALGORITHMS
    ]
    summaries = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        future_to_alg = {pool.submit(run_one, task): task["algorithm"] for task in tasks}
        for future in as_completed(future_to_alg):
            alg = future_to_alg[future]
            try:
                summary = future.result()
            except Exception as exc:
                summary = {
                    "case_id": case.case_id,
                    "algorithm_key": alg["key"],
                    "algorithm_label": alg["label"],
                    "success": False,
                    "initial_residual": math.nan,
                    "final_residual": math.nan,
                    "best_residual": math.nan,
                    "termination_reason": f"runner_exception:{type(exc).__name__}:{exc}",
                    "raw_path": "",
                }
            summaries.append(summary)
            print(
                f"{alg['label']}: best={float(summary.get('best_residual', math.nan)):.3e}, "
                f"final={float(summary.get('final_residual', math.nan)):.3e}, "
                f"success={bool(summary.get('success', False))}, "
                f"ssn={summary.get('accepted_ssn_steps', '')}, "
                f"eg={summary.get('accepted_eg_steps', '')}, "
                f"ppa={summary.get('accepted_ppa_steps', '')}, "
                f"term={summary.get('termination_reason', '')}",
                flush=True,
            )
    summary = pd.DataFrame(summaries).sort_values("best_residual", kind="stable")
    summary_dir = output_root / "results" / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_dir / "ad_ridge_algorithm_summary.csv", index=False)
    manifest = collect(output_root, float(args.tol), start)
    print(json.dumps(manifest, indent=2), flush=True)
    print(summary.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
