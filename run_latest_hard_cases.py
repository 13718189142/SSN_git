"""Focused rerun of the three documented hard cases with current code."""

from __future__ import annotations

from dataclasses import replace
import json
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

from full_exp_line.algorithms import candidate_projectors, run_method  # noqa: E402
from full_exp_line.experiments import METHOD_LABELS, build_problem, default_params, default_specs  # noqa: E402
from full_exp_line.plotting import make_all_plots  # noqa: E402
from full_exp_line.tables import write_all_tables  # noqa: E402


HARD_PROBLEMS = [
    "s1_neartie_seed72",
    "s1_neartie_seed73",
    "s1_restoration_stress_maxloss",
]

METHODS = [
    "hybrid_full",
    "hybrid_line_fixed",
    "hybrid_line_armijo",
    "hybrid_line_residual_only",
]


def _problem_specs() -> dict[str, object]:
    specs = {spec.problem_id: spec for spec in default_specs("paper")}
    missing = [problem_id for problem_id in HARD_PROBLEMS if problem_id not in specs]
    if missing:
        raise KeyError(f"missing hard-case specs: {missing}")
    return specs


def _initial_candidate_diagnostics(problem) -> dict[str, object]:
    w = np.zeros(problem.d, dtype=float)
    lam = problem.restored_lambda(w, problem.sigma.copy()).value
    candidates = candidate_projectors(problem, w, lam)
    return {
        "problem_id": problem.problem_id,
        "initial_candidate_count": len(candidates),
        "first_candidate": candidates[0][0] if candidates else "",
        "last_candidate": candidates[-1][0] if candidates else "",
        "max_block_count": max((len(projector.blocks) for _, projector in candidates), default=0),
    }


def _plot_hard_case_convergence(traces: pd.DataFrame, output_root: Path, x_field: str, stem: str, xlabel: str) -> None:
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "hybrid_full": "#0072B2",
        "hybrid_line_fixed": "#009E73",
        "hybrid_line_armijo": "#E69F00",
        "hybrid_line_residual_only": "#56B4E9",
    }
    styles = {
        "hybrid_full": "-",
        "hybrid_line_fixed": "--",
        "hybrid_line_armijo": "-.",
        "hybrid_line_residual_only": (0, (3, 1, 1, 1)),
    }
    fig, axes = plt.subplots(len(HARD_PROBLEMS), 1, figsize=(7.2, 7.8), sharey=True)
    for ax, problem_id in zip(np.atleast_1d(axes), HARD_PROBLEMS):
        data = traces[traces["problem_id"] == problem_id].copy()
        for method, group in data.groupby("method", sort=False):
            group = group[group["event_type"].isin(["INIT", "SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK", "FAIL", "STOP"])]
            group = group.sort_values(["cum_time_sec", "k"])
            xs = pd.to_numeric(group[x_field], errors="coerce").fillna(0.0)
            ys = pd.to_numeric(group["residual_norm"], errors="coerce").clip(lower=1e-16)
            ax.plot(
                xs,
                ys,
                label=METHOD_LABELS.get(method, method),
                color=colors.get(method, "#333333"),
                linestyle=styles.get(method, "-"),
                linewidth=1.25,
            )
        ax.axhline(1e-12, color="0.35", linestyle=":", linewidth=0.9)
        ax.set_yscale("log")
        if x_field == "cum_time_sec":
            ax.set_xscale("symlog", linthresh=1e-2)
        ax.set_title(problem_id.replace("_", " "), fontsize=9)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$||R(z_k)||$")
        ax.grid(True, which="major", color="0.88", linewidth=0.6)
        ax.grid(True, which="minor", color="0.93", linewidth=0.35)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    output_root = Path("full_exp_line/hard_cases_latest_alljacobian_20260531")
    output_root.mkdir(parents=True, exist_ok=True)
    specs = _problem_specs()
    params = replace(
        default_params("paper"),
        max_outer=160,
        max_inner=0,
        time_limit=180.0,
        rho_E=0.5,
        rho_N=0.9,
        eta_N=1.0,
        forcing_abs_floor=1e-12,
        compat_abs_tol=1e-12,
        projector_tol=1e-10,
        tol=1e-12,
    )
    start = perf_counter()
    all_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    for problem_id in HARD_PROBLEMS:
        problem = build_problem(specs[problem_id])
        candidate_rows.append(_initial_candidate_diagnostics(problem))
        problem_dir = output_root / "results" / "raw" / problem_id
        problem_dir.mkdir(parents=True, exist_ok=True)
        for method in METHODS:
            print(f"RUN {problem_id} {method}", flush=True)
            rows = run_method(problem, method, params, output_root)
            for row in rows:
                row["method_label"] = METHOD_LABELS.get(method, method)
                row["suite"] = "hard_cases_latest_alljacobian"
            pd.DataFrame(rows).to_csv(problem_dir / f"{problem_id}_{method}.csv", index=False)
            all_rows.extend(rows)

    traces = pd.DataFrame(all_rows)
    raw_dir = output_root / "results" / "raw"
    summary_dir = output_root / "results" / "summary"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    traces.to_csv(raw_dir / "traces.csv", index=False)
    pd.DataFrame(candidate_rows).to_csv(summary_dir / "initial_candidate_counts.csv", index=False)
    write_all_tables(output_root, traces, pd.DataFrame())
    make_all_plots(output_root, traces)
    _plot_hard_case_convergence(traces, output_root, "k", "hard_cases_latest_convergence_by_iteration", "Outer iteration")
    _plot_hard_case_convergence(traces, output_root, "cum_time_sec", "hard_cases_latest_convergence_by_time", "Cumulative time (s)")

    elapsed = perf_counter() - start
    manifest = {
        "suite": "hard_cases_latest_alljacobian",
        "elapsed_seconds": elapsed,
        "output_root": str(output_root.resolve()),
    }
    config = {
        "params": params.__dict__,
        "problems": HARD_PROBLEMS,
        "methods": METHODS,
        "candidate_logic": "fixed-sorting-branch all K with support(nu) subset K subset active_cuts",
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output_root / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    summary = pd.read_csv(summary_dir / "main_performance.csv")
    columns = ["problem_id", "method", "success", "final_residual", "outer_iterations", "total_time", "fraction_eg_fallback"]
    print(summary[columns].to_string(index=False))
    print(f"Done: {output_root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
