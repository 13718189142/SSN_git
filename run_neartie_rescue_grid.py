"""Rescue-grid diagnostics for near-tie top-k cases that still fail."""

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

from full_exp_line.algorithms import AlgorithmParams, run_method
from full_exp_line.experiments import METHOD_LABELS, ProblemSpec, _update_objective_gaps, build_problem
from full_exp_line.run_neartie_diagnostics import summarize_case


def specs() -> list[ProblemSpec]:
    return [
        ProblemSpec(
            "rescue_top05_seed71",
            "rescue-seed",
            "squared",
            70,
            8,
            71,
            "topk",
            0.05,
            kappa=100.0,
            outlier_or_flip=0.05,
            tau_tie=1e-10,
            methods=("hybrid_line_fixed",),
        ),
        ProblemSpec(
            "rescue_top10_seed12",
            "rescue-topfrac",
            "squared",
            70,
            8,
            12,
            "topk",
            0.10,
            kappa=100.0,
            outlier_or_flip=0.05,
            tau_tie=1e-10,
            methods=("hybrid_line_fixed",),
        ),
        ProblemSpec(
            "rescue_top20_seed12",
            "rescue-topfrac",
            "squared",
            70,
            8,
            12,
            "topk",
            0.20,
            kappa=100.0,
            outlier_or_flip=0.05,
            tau_tie=1e-10,
            methods=("hybrid_line_fixed",),
        ),
    ]


def base_params() -> AlgorithmParams:
    return AlgorithmParams(
        max_outer=60,
        max_inner=0,
        time_limit=70.0,
        tol=1e-12,
        rho_E=0.5,
        rho_N=0.9,
        forcing_abs_floor=1e-12,
        eg_stagnation_window=500,
        eg_stagnation_rtol=1e-10,
        eg_stagnation_atol=1e-16,
        profile_limit_per_run=1,
    )


def cases() -> list[tuple[str, str, AlgorithmParams]]:
    base = base_params()
    loose = replace(base, eg_stagnation_window=5000, eg_stagnation_rtol=1e-12)
    eta = replace(base, eta_N=1e8)
    eta_loose = replace(loose, eta_N=1e8)
    return [
        ("fixed_base_long", "hybrid_line_fixed", base),
        ("fixed_loose_stag_long", "hybrid_line_fixed", loose),
        ("fixed_eta1e8_long", "hybrid_line_fixed", eta),
        ("fixed_eta1e8_loose_long", "hybrid_line_fixed", eta_loose),
    ]


def run_case(spec: ProblemSpec, label: str, method: str, params: AlgorithmParams, output_root: Path) -> list[dict[str, object]]:
    problem = build_problem(spec)
    rows = run_method(problem, method, params, output_root)
    for row in rows:
        row["diagnostic_label"] = label
        row["method_label"] = METHOD_LABELS.get(method, method)
        row["suite"] = "near_tie_rescue_grid"
    return rows


def make_summary(traces: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (_, _, _), group in traces.groupby(["diagnostic_label", "problem_id", "method"], sort=False):
        rows.append(summarize_case(group))
    return pd.DataFrame(rows)


def save_incremental(output_root: Path, rows: list[dict[str, object]]) -> pd.DataFrame:
    _update_objective_gaps(rows)
    traces = pd.DataFrame(rows)
    raw_dir = output_root / "results" / "raw"
    summary_dir = output_root / "results" / "summary"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    traces.to_csv(raw_dir / "rescue_traces.csv", index=False)
    summary = make_summary(traces)
    summary.to_csv(summary_dir / "rescue_summary.csv", index=False)
    return summary


def plot_summary(summary: pd.DataFrame, output_root: Path) -> None:
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = summary.copy()
    df["case"] = df["problem_id"].astype(str) + "\n" + df["diagnostic_label"].astype(str)
    df["log_residual"] = np.log10(np.maximum(df["final_residual"].astype(float), np.finfo(float).tiny))
    for problem_id, group in df.groupby("problem_id", sort=False):
        fig, ax = plt.subplots(figsize=(8.0, 3.6))
        x = np.arange(len(group))
        colors = np.where(group["success"], "#009E73", "#D55E00")
        ax.bar(x, group["log_residual"], color=colors)
        ax.axhline(-12.0, color="#555555", linewidth=0.9, linestyle=(0, (3, 2)))
        ax.set_xticks(x)
        ax.set_xticklabels(group["diagnostic_label"], rotation=55, ha="right", fontsize=7)
        ax.set_title(problem_id)
        ax.set_ylabel(r"$\log_{10}$ final residual")
        ax.grid(True, axis="y", color="#DDDDDD", linewidth=0.5)
        fig.tight_layout()
        stem = f"rescue_{problem_id}".replace("/", "_")
        fig.savefig(fig_dir / f"{stem}.png", dpi=260)
        fig.savefig(fig_dir / f"{stem}.pdf")
        plt.close(fig)


def main() -> int:
    output_root = Path("full_exp_line/near_tie_rescue_grid").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    trace_path = output_root / "results" / "raw" / "rescue_traces.csv"
    rows: list[dict[str, object]] = []
    completed: set[tuple[str, str, str]] = set()
    if trace_path.exists():
        existing = pd.read_csv(trace_path)
        rows = existing.to_dict("records")
        for problem_id, label, method in existing.groupby(["problem_id", "diagnostic_label", "method"]).groups:
            completed.add((str(problem_id), str(label), str(method)))
    for spec in specs():
        for label, method, params in cases():
            key = (spec.problem_id, label, method)
            if key in completed:
                continue
            rows.extend(run_case(spec, label, method, params, output_root))
            save_incremental(output_root, rows)
    summary = save_incremental(output_root, rows)
    plot_summary(summary, output_root)
    elapsed = perf_counter() - start
    (output_root / "run_config.json").write_text(
        json.dumps(
            {
                "elapsed_seconds": elapsed,
                "cases": [
                    {"label": label, "method": method, "params": params.__dict__}
                    for label, method, params in cases()
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_root / "manifest.json").write_text(
        json.dumps({"elapsed_seconds": elapsed, "rows": int(len(rows)), "output_root": str(output_root)}, indent=2),
        encoding="utf-8",
    )
    print(f"Done: {output_root}")
    print(
        summary[
            [
                "problem_id",
                "diagnostic_label",
                "method",
                "success",
                "final_residual",
                "eg_success",
                "eg_stagnation",
                "forcing_fail_rows",
                "max_theta_k",
            ]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
