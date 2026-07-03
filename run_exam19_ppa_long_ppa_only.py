"""Long PPA-only rerun on the exam19 priority hard cases."""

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
from full_exp_line.experiments import build_problem, default_params, default_specs  # noqa: E402

HARD_PROBLEMS = [
    "s1_neartie_seed72",
    "s1_neartie_seed73",
    "s1_restoration_stress_maxloss",
]

OUTPUT_ROOT = Path("outputs") / "exam19_ppa_long_ppa_only"
TOL = 1e-12
TIME_LIMIT = 300.0
MAX_OUTER = 1000


def _common_params() -> AlgorithmParams:
    return replace(
        default_params("paper"),
        max_outer=MAX_OUTER,
        max_inner=0,
        time_limit=TIME_LIMIT,
        rho_E=0.5,
        rho_N=0.9,
        eta_N=1.0,
        forcing_abs_floor=1e-12,
        compat_abs_tol=1e-12,
        projector_tol=1e-10,
        tol=TOL,
        ppa_beta=0.0,
        ppa_kappa1=0.02,
        ppa_c=0.01,
        ppa_target_rel=0.1,
        ppa_target_quad=10.0,
        ppa_mu_use_fallback_count=True,
        ppa_max_inner_iters=40,
    )


def _old_accept_params() -> AlgorithmParams:
    return replace(
        _common_params(),
        ppa_reject_failed_certificate=False,
        ppa_target_summable_eps0=None,
        ppa_envelope_window=0,
    )


def _cert_only_params() -> AlgorithmParams:
    return replace(
        _common_params(),
        ppa_reject_failed_certificate=True,
        ppa_target_summable_eps0=None,
        ppa_envelope_window=0,
    )


def _envelope_params() -> AlgorithmParams:
    return replace(
        _common_params(),
        ppa_reject_failed_certificate=True,
        ppa_target_summable_eps0=1.0,
        ppa_target_summable_delta=0.1,
        ppa_envelope_window=50,
        ppa_envelope_xi0=10.0,
        ppa_envelope_delta=0.1,
        ppa_envelope_eps0=1e-12,
    )


VARIANTS = {
    "ppa_old_accept": ("PPA old accept", _old_accept_params),
    "ppa_cert_only": ("PPA cert only", _cert_only_params),
    "ppa_envelope": ("PPA envelope", _envelope_params),
}


def _problem_specs() -> dict[str, object]:
    specs = {spec.problem_id: spec for spec in default_specs("paper")}
    missing = [problem_id for problem_id in HARD_PROBLEMS if problem_id not in specs]
    if missing:
        raise KeyError(f"missing hard-case specs: {missing}")
    return specs


def _truthy_series(frame: pd.DataFrame, col: str) -> pd.Series:
    if col not in frame:
        return pd.Series(False, index=frame.index)
    s = frame[col]
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def _run_one(problem_id: str, variant: str) -> dict[str, object]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    specs = _problem_specs()
    problem = build_problem(specs[problem_id])
    label, params_factory = VARIANTS[variant]
    params = params_factory()
    started = perf_counter()
    rows = run_method(problem, "hybrid_ppa_inner", params, OUTPUT_ROOT)
    elapsed = perf_counter() - started
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["variant"] = variant
        frame["variant_label"] = label
        frame["algorithm"] = label
        frame["suite"] = "exam19_ppa_long_ppa_only"
        frame["tol"] = TOL
        frame["time_limit_setting"] = TIME_LIMIT
        frame["max_outer_setting"] = MAX_OUTER
    residual = pd.to_numeric(frame["residual_norm"], errors="coerce") if not frame.empty else pd.Series(dtype=float)
    final_residual = float(residual.dropna().iloc[-1]) if not residual.dropna().empty else np.inf
    best_residual = float(residual.min()) if not residual.empty else np.inf
    active = frame[~frame["event_type"].isin(["INIT", "STOP"])] if not frame.empty else frame
    ppa_attempt = frame[pd.to_numeric(frame.get("ppa_mu", pd.Series(dtype=object)), errors="coerce").notna()] if not frame.empty else frame
    ppa_accept = frame[frame["event_type"].eq("PPA_FALLBACK")] if not frame.empty else frame
    ppa_reject_to_eg = frame[
        frame["event_type"].eq("EG_FALLBACK")
        & pd.to_numeric(frame.get("ppa_mu", pd.Series(dtype=object)), errors="coerce").notna()
    ] if not frame.empty else frame
    termination = ""
    if not frame.empty and "termination_reason" in frame:
        terms = frame["termination_reason"].astype(str)
        terms = terms[terms.str.len() > 0]
        termination = str(terms.iloc[-1]) if not terms.empty else ""
    raw_dir = OUTPUT_ROOT / "results" / "raw" / problem_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(raw_dir / f"{problem_id}_{variant}.csv", index=False)
    summary = {
        "problem_id": problem_id,
        "variant": variant,
        "variant_label": label,
        "success": bool(best_residual <= TOL),
        "final_residual": final_residual,
        "best_residual": best_residual,
        "outer_iterations": int(pd.to_numeric(active["k"], errors="coerce").max()) if not active.empty else 0,
        "wall_time": elapsed,
        "total_trace_time": float(pd.to_numeric(frame["cum_time_sec"], errors="coerce").max()) if not frame.empty else 0.0,
        "ssn_accept_count": int(frame["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK"]).sum()) if not frame.empty else 0,
        "eg_count": int(frame["event_type"].eq("EG_FALLBACK").sum()) if not frame.empty else 0,
        "ppa_accept_count": int(frame["event_type"].eq("PPA_FALLBACK").sum()) if not frame.empty else 0,
        "ppa_attempt_count": int(len(ppa_attempt)),
        "ppa_reject_to_eg_count": int(len(ppa_reject_to_eg)),
        "ppa_certificate_pass_rate": float(_truthy_series(ppa_attempt, "accepted_ppa_tolerance").mean()) if len(ppa_attempt) else np.nan,
        "ppa_envelope_pass_rate": float(_truthy_series(ppa_attempt, "ppa_envelope_passed").mean()) if len(ppa_attempt) else np.nan,
        "median_ppa_inner_iters": float(pd.to_numeric(ppa_attempt.get("ppa_inner_iters", pd.Series(dtype=object)), errors="coerce").median()) if len(ppa_attempt) else np.nan,
        "median_ppa_linear_ratio": float(pd.to_numeric(ppa_accept.get("residual_ratio_after_step", pd.Series(dtype=object)), errors="coerce").median()) if len(ppa_accept) else np.nan,
        "termination_reason": termination,
    }
    return summary


def _plot_convergence(traces: pd.DataFrame, output_root: Path, x_field: str, stem: str, xlabel: str) -> None:
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "ppa_old_accept": "#4E79A7",
        "ppa_cert_only": "#F28E2B",
        "ppa_envelope": "#59A14F",
    }
    fig, axes = plt.subplots(len(HARD_PROBLEMS), 1, figsize=(7.5, 7.9), sharey=True)
    for ax, problem_id in zip(np.atleast_1d(axes), HARD_PROBLEMS):
        data = traces[traces["problem_id"] == problem_id].copy()
        for variant, group in data.groupby("variant", sort=False):
            keep = group[group["event_type"].isin(["INIT", "STOP", "SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK", "PPA_FALLBACK", "FAIL"])]
            keep = keep.sort_values(["cum_time_sec", "k"])
            xs = pd.to_numeric(keep[x_field], errors="coerce").fillna(0.0)
            ys = pd.to_numeric(keep["residual_norm"], errors="coerce").clip(lower=1e-16)
            ax.plot(xs, ys, label=VARIANTS[variant][0], color=colors.get(variant, "#333333"), linewidth=1.35)
        ax.axhline(TOL, color="0.35", linestyle=":", linewidth=0.9)
        ax.set_yscale("log")
        if x_field == "cum_time_sec":
            ax.set_xscale("symlog", linthresh=1e-2)
        ax.set_title(problem_id.replace("_", " "), fontsize=9)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("residual norm")
        ax.grid(True, which="major", alpha=0.3)
        ax.grid(True, which="minor", alpha=0.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fig_dir / f"{stem}.png", dpi=240, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_best(summary: pd.DataFrame, output_root: Path) -> None:
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pivot = summary.pivot(index="problem_id", columns="variant", values="best_residual").reindex(HARD_PROBLEMS)
    fig, ax = plt.subplots(figsize=(8.9, 4.2))
    x = np.arange(len(HARD_PROBLEMS))
    width = 0.24
    colors = ["#4E79A7", "#F28E2B", "#59A14F"]
    for i, variant in enumerate(VARIANTS):
        vals = pivot[variant].to_numpy() if variant in pivot.columns else np.full(len(HARD_PROBLEMS), np.nan)
        ax.bar(x + (i - 1) * width, np.maximum(vals, 1e-16), width=width, label=VARIANTS[variant][0], color=colors[i])
    ax.axhline(TOL, color="0.35", linestyle=":", linewidth=0.9)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([p.replace("s1_", "").replace("_", " ") for p in HARD_PROBLEMS], rotation=8, ha="right")
    ax.set_ylabel("best residual")
    ax.set_title("Long PPA-only hard-case rerun")
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(fig_dir / "exam19_ppa_long_best_residuals.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    jobs = [(problem_id, variant) for problem_id in HARD_PROBLEMS for variant in VARIANTS]
    max_workers = min(len(jobs), max(1, os.cpu_count() or 1))
    summaries: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_run_one, problem_id, variant): (problem_id, variant) for problem_id, variant in jobs}
        for future in as_completed(futures):
            problem_id, variant = futures[future]
            result = future.result()
            summaries.append(result)
            print(f"DONE {problem_id} {variant}: best={result['best_residual']:.3e} final={result['final_residual']:.3e}", flush=True)

    summary = pd.DataFrame(summaries).sort_values(["problem_id", "variant"])
    summary_dir = OUTPUT_ROOT / "results" / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_dir / "exam19_ppa_long_summary.csv", index=False)
    raw_files = sorted((OUTPUT_ROOT / "results" / "raw").glob("*/*.csv"))
    traces = pd.concat([pd.read_csv(path) for path in raw_files], ignore_index=True) if raw_files else pd.DataFrame()
    traces.to_csv(OUTPUT_ROOT / "results" / "raw" / "exam19_ppa_long_traces.csv", index=False)
    if not traces.empty:
        _plot_convergence(traces, OUTPUT_ROOT, "k", "exam19_ppa_long_by_iteration", "outer iteration")
        _plot_convergence(traces, OUTPUT_ROOT, "cum_time_sec", "exam19_ppa_long_by_time", "time (s)")
    _plot_best(summary, OUTPUT_ROOT)
    config = {
        "suite": "exam19_ppa_long_ppa_only",
        "problems": HARD_PROBLEMS,
        "variants": list(VARIANTS.keys()),
        "tol": TOL,
        "time_limit": TIME_LIMIT,
        "max_outer": MAX_OUTER,
        "elapsed_seconds": perf_counter() - started,
        "params": {name: factory().__dict__ for name, (_, factory) in VARIANTS.items()},
        "output_root": str(OUTPUT_ROOT.resolve()),
    }
    (OUTPUT_ROOT / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(f"Done: {OUTPUT_ROOT.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
