"""Run fixed-target certified PPA-retry variants on the fixed-confirm non-hard PPA examples with tol=1e-12."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from full_exp_line.algorithms import AlgorithmParams, run_method  # noqa: E402
from full_exp_line.run_ppa_experiments import build_problem  # noqa: E402

PROBLEMS = [
    "dense_ridge_quadratic",
    "topk_quadratic",
    "tie_boundary_quadratic",
    "rank_deficient_quadratic",
]
SEEDS = list(range(20))
OUTPUT_ROOT = Path("outputs") / "ppa_fixed_target_retry_tol1e12_confirm"
TOL = 1e-12
TIME_LIMIT = 120.0
MAX_OUTER = 10000
N = 40
D = 10


def _common_params() -> AlgorithmParams:
    return AlgorithmParams(
        max_outer=MAX_OUTER,
        max_inner=0,
        time_limit=TIME_LIMIT,
        tol=TOL,
        rho_E=0.5,
        rho_N=0.9,
        c_pi=10.0,
        forcing_abs_floor=1e-12,
        ppa_beta=0.0,
        ppa_kappa1=0.02,
        ppa_c=0.01,
        ppa_target_rel=0.1,
        ppa_target_quad=None,
        ppa_target_summable_eps0=1.0,
        ppa_target_summable_delta=0.1,
        ppa_mu_use_fallback_count=True,
        ppa_reject_failed_certificate=True,
        ppa_max_inner_iters=40,
        ppa_retry_max_attempts=8,
        ppa_retry_gamma_mu=2.0,
        ppa_retry_inner_growth=2.0,
        ppa_retry_exhausted_to_eg=False,
        ppa_retry_fixed_target=True,
        ppa_inner_abs_floor=1e-12,
        ppa_retry_robust_phase=True,
        ppa_robust_maxiter=200,
    )


def _retry_cert_params() -> AlgorithmParams:
    return replace(_common_params(), ppa_envelope_window=0)


def _retry_envelope_params() -> AlgorithmParams:
    return replace(
        _common_params(),
        ppa_envelope_window=50,
        ppa_envelope_xi0=10.0,
        ppa_envelope_delta=0.1,
        ppa_envelope_eps0=1e-12,
    )


VARIANTS = {
    "fixed_target_retry_cert": ("fixed target retry", _retry_cert_params),
    "fixed_target_retry_envelope": ("fixed target retry + envelope", _retry_envelope_params),
}


def _truthy_series(frame: pd.DataFrame, col: str) -> pd.Series:
    if col not in frame:
        return pd.Series(False, index=frame.index)
    s = frame[col]
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def _run_one(problem_type: str, seed: int, variant: str) -> dict[str, object]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    label, params_factory = VARIANTS[variant]
    params = params_factory()
    problem = build_problem(problem_type, N, D, seed)
    started = perf_counter()
    rows = run_method(problem, "hybrid_ppa_inner", params, OUTPUT_ROOT)
    elapsed = perf_counter() - started
    frame = pd.DataFrame(rows)
    run_id = f"{variant}__{problem_type}__seed{seed}"
    if not frame.empty:
        frame["run_id"] = run_id
        frame["variant"] = variant
        frame["variant_label"] = label
        frame["algorithm"] = label
        frame["problem_type"] = problem_type
        frame["suite"] = "ppa_fixed_target_retry_tol1e12_confirm"
        frame["tol"] = TOL
        frame["time_limit_setting"] = TIME_LIMIT
        frame["max_outer_setting"] = MAX_OUTER
        residual = pd.to_numeric(frame["residual_norm"], errors="coerce")
        prev = residual.shift(1)
        tiny = np.finfo(float).tiny
        frame["r"] = prev
        frame["r_next"] = residual
        frame["ratio_linear"] = residual / np.maximum(prev, tiny)
        frame.loc[frame["event_type"].isin(["INIT", "STOP"]), ["r", "ratio_linear"]] = np.nan
    else:
        residual = pd.Series(dtype=float)
    final_residual = float(residual.dropna().iloc[-1]) if not residual.dropna().empty else np.inf
    best_residual = float(residual.min()) if not residual.empty else np.inf
    active = frame[~frame["event_type"].isin(["INIT", "STOP"])] if not frame.empty else frame
    ppa_attempt = frame[pd.to_numeric(frame.get("ppa_mu", pd.Series(dtype=object)), errors="coerce").notna()] if not frame.empty else frame
    ppa_accept = frame[frame["event_type"].eq("PPA_FALLBACK")] if not frame.empty else frame
    fail_rows = frame[frame["event_type"].eq("FAIL")] if not frame.empty else frame
    termination = ""
    if not frame.empty and "termination_reason" in frame:
        terms = frame["termination_reason"].astype(str)
        terms = terms[(terms.str.len() > 0) & (terms != "nan")]
        termination = str(terms.iloc[-1]) if not terms.empty else ""
    if not termination and not fail_rows.empty:
        last_fail = fail_rows.iloc[-1]
        termination = str(last_fail.get("ppa_retry_final_reject_reason", "")) or str(last_fail.get("reject_reason_full", "")) or "fail"
    raw_dir = OUTPUT_ROOT / "results" / "raw" / problem_type
    raw_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(raw_dir / f"{run_id}.csv", index=False)
    return {
        "run_id": run_id,
        "problem": problem_type,
        "problem_id": problem.problem_id,
        "seed": seed,
        "variant": variant,
        "variant_label": label,
        "success": bool(final_residual <= TOL),
        "final_residual": final_residual,
        "best_residual": best_residual,
        "outer_iterations": int(pd.to_numeric(active["k"], errors="coerce").max()) if not active.empty else 0,
        "wall_time": elapsed,
        "total_trace_time": float(pd.to_numeric(frame["cum_time_sec"], errors="coerce").max()) if not frame.empty else 0.0,
        "ssn_accept_count": int(frame["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK"]).sum()) if not frame.empty else 0,
        "eg_count": int(frame["event_type"].eq("EG_FALLBACK").sum()) if not frame.empty else 0,
        "ppa_accept_count": int(frame["event_type"].eq("PPA_FALLBACK").sum()) if not frame.empty else 0,
        "ppa_attempt_rows": int(len(ppa_attempt)),
        "ppa_certificate_pass_rate": float(_truthy_series(ppa_attempt, "accepted_ppa_tolerance").mean()) if len(ppa_attempt) else np.nan,
        "ppa_envelope_pass_rate": float(_truthy_series(ppa_attempt, "ppa_envelope_passed").mean()) if len(ppa_attempt) else np.nan,
        "median_ppa_retry_attempts": float(pd.to_numeric(ppa_attempt.get("ppa_retry_attempts", pd.Series(dtype=object)), errors="coerce").median()) if len(ppa_attempt) else np.nan,
        "max_ppa_retry_attempts": float(pd.to_numeric(ppa_attempt.get("ppa_retry_attempts", pd.Series(dtype=object)), errors="coerce").max()) if len(ppa_attempt) else np.nan,
        "median_ppa_inner_iters": float(pd.to_numeric(ppa_attempt.get("ppa_inner_iters", pd.Series(dtype=object)), errors="coerce").median()) if len(ppa_attempt) else np.nan,
        "median_ppa_cg_iters": float(pd.to_numeric(ppa_attempt.get("ppa_cg_iters_total", pd.Series(dtype=object)), errors="coerce").median()) if len(ppa_attempt) else np.nan,
        "median_ppa_linear_ratio": float(pd.to_numeric(ppa_accept.get("residual_ratio_after_step", pd.Series(dtype=object)), errors="coerce").median()) if len(ppa_accept) else np.nan,
        "last_ppa_reject_reason": str(ppa_attempt.get("ppa_retry_final_reject_reason", pd.Series(dtype=object)).astype(str).iloc[-1]) if len(ppa_attempt) else "",
        "termination_reason": termination,
    }


def _aggregate(summary: pd.DataFrame, output_root: Path) -> pd.DataFrame:
    def p90(s: pd.Series) -> float:
        return float(pd.to_numeric(s, errors="coerce").quantile(0.9))
    agg = (
        summary.groupby(["variant", "problem"], sort=False)
        .agg(
            runs=("success", "size"),
            successes=("success", "sum"),
            median_final_residual=("final_residual", "median"),
            p90_final_residual=("final_residual", p90),
            max_final_residual=("final_residual", "max"),
            median_wall_time=("wall_time", "median"),
            median_outer_iterations=("outer_iterations", "median"),
            median_retry_attempts=("median_ppa_retry_attempts", "median"),
            max_retry_attempts=("max_ppa_retry_attempts", "max"),
            median_ppa_linear_ratio=("median_ppa_linear_ratio", "median"),
        )
        .reset_index()
    )
    agg["success_rate"] = agg["successes"] / agg["runs"]
    agg.to_csv(output_root / "results" / "summary" / "ppa_fixed_target_retry_tol1e12_confirm_by_problem.csv", index=False)
    overall = (
        summary.groupby("variant", sort=False)
        .agg(
            runs=("success", "size"),
            successes=("success", "sum"),
            median_final_residual=("final_residual", "median"),
            p90_final_residual=("final_residual", p90),
            max_final_residual=("final_residual", "max"),
            median_wall_time=("wall_time", "median"),
            median_outer_iterations=("outer_iterations", "median"),
            median_retry_attempts=("median_ppa_retry_attempts", "median"),
        )
        .reset_index()
    )
    overall["success_rate"] = overall["successes"] / overall["runs"]
    overall.to_csv(output_root / "results" / "summary" / "ppa_fixed_target_retry_tol1e12_confirm_overall.csv", index=False)
    return agg


def _plot(summary: pd.DataFrame, by_problem: pd.DataFrame, output_root: Path) -> None:
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {"fixed_target_retry_cert": "#0072B2", "fixed_target_retry_envelope": "#009E73"}
    labels = {key: value[0] for key, value in VARIANTS.items()}
    x = np.arange(len(PROBLEMS))
    width = 0.32
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for i, variant in enumerate(VARIANTS):
        panel = by_problem[by_problem["variant"] == variant].set_index("problem").reindex(PROBLEMS)
        axes[0].bar(x + (i - 0.5) * width, panel["successes"], width=width, label=labels[variant], color=colors[variant])
        axes[1].bar(x + (i - 0.5) * width, np.maximum(panel["median_final_residual"], 1e-16), width=width, label=labels[variant], color=colors[variant])
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([p.replace("_quadratic", "").replace("_", " ") for p in PROBLEMS], rotation=14, ha="right")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("successes / 20 seeds")
    axes[0].set_ylim(0, 20)
    axes[0].set_title("Success by problem")
    axes[1].set_yscale("log")
    axes[1].axhline(TOL, color="0.35", linestyle=":", linewidth=0.9)
    axes[1].set_ylabel("median final residual")
    axes[1].set_title("Accuracy")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "ppa_fixed_target_retry_tol1e12_confirm_leaderboard.png", dpi=240, bbox_inches="tight")
    fig.savefig(fig_dir / "ppa_fixed_target_retry_tol1e12_confirm_leaderboard.pdf", bbox_inches="tight")
    plt.close(fig)

    raw_files = sorted((output_root / "results" / "raw").glob("*/*.csv"))
    traces = pd.concat([pd.read_csv(path) for path in raw_files], ignore_index=True) if raw_files else pd.DataFrame()
    if traces.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.4), sharex=False)
    for ax, problem in zip(axes.flat, PROBLEMS):
        panel = traces[traces["problem_type"] == problem].copy()
        for variant in VARIANTS:
            g = panel[panel["variant"] == variant].copy()
            if g.empty:
                continue
            # Median residual over seeds on a normalized outer-iteration grid.
            curves = []
            max_k = int(pd.to_numeric(g["k"], errors="coerce").max())
            for _, run in g.groupby("run_id"):
                run = run.sort_values("k")
                kk = pd.to_numeric(run["k"], errors="coerce").to_numpy(dtype=float)
                rr = pd.to_numeric(run["residual_norm"], errors="coerce").to_numpy(dtype=float)
                mask = np.isfinite(kk) & np.isfinite(rr)
                kk = kk[mask]
                rr = rr[mask]
                if kk.size == 0:
                    continue
                grid = np.arange(0, max_k + 1)
                curves.append(pd.Series(rr, index=kk.astype(int)).reindex(grid).ffill().bfill().to_numpy())
            if curves:
                arr = np.vstack(curves)
                ax.plot(np.arange(arr.shape[1]), np.nanmedian(arr, axis=0), color=colors[variant], label=labels[variant], linewidth=1.4)
        ax.axhline(TOL, color="0.35", linestyle=":", linewidth=0.9)
        ax.set_yscale("log")
        ax.set_title(problem.replace("_quadratic", "").replace("_", " "), fontsize=9)
        ax.set_xlabel("outer iteration")
        ax.set_ylabel("median residual")
        ax.grid(True, which="major", alpha=0.25)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fig_dir / "ppa_fixed_target_retry_tol1e12_confirm_median_R_vs_iteration.png", dpi=240, bbox_inches="tight")
    fig.savefig(fig_dir / "ppa_fixed_target_retry_tol1e12_confirm_median_R_vs_iteration.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "results" / "raw").mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "results" / "summary").mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    jobs = [(problem, seed, variant) for problem in PROBLEMS for seed in SEEDS for variant in VARIANTS]
    max_workers = min(len(jobs), max(1, os.cpu_count() or 1))
    summaries: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_run_one, problem, seed, variant): (problem, seed, variant) for problem, seed, variant in jobs}
        for future in as_completed(futures):
            problem, seed, variant = futures[future]
            result = future.result()
            summaries.append(result)
            print(f"DONE {problem} seed={seed} {variant}: final={result['final_residual']:.3e} stop={result['termination_reason']}", flush=True)
    summary = pd.DataFrame(summaries).sort_values(["problem", "seed", "variant"])
    summary_path = OUTPUT_ROOT / "results" / "summary" / "ppa_fixed_target_retry_tol1e12_confirm_summary.csv"
    summary.to_csv(summary_path, index=False)
    by_problem = _aggregate(summary, OUTPUT_ROOT)
    _plot(summary, by_problem, OUTPUT_ROOT)
    config = {
        "suite": "ppa_fixed_target_retry_tol1e12_confirm",
        "problems": PROBLEMS,
        "seeds": SEEDS,
        "variants": list(VARIANTS.keys()),
        "tol": TOL,
        "time_limit": TIME_LIMIT,
        "max_outer": MAX_OUTER,
        "n": N,
        "d": D,
        "elapsed_seconds": perf_counter() - started,
        "params": {name: factory().__dict__ for name, (_, factory) in VARIANTS.items()},
        "output_root": str(OUTPUT_ROOT.resolve()),
    }
    (OUTPUT_ROOT / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(pd.read_csv(OUTPUT_ROOT / "results" / "summary" / "ppa_fixed_target_retry_tol1e12_confirm_overall.csv").to_string(index=False), flush=True)
    print(by_problem.to_string(index=False), flush=True)
    print(f"Done: {OUTPUT_ROOT.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
