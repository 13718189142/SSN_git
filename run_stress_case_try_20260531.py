"""Focused reruns for the restoration-stress hard case."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import full_exp_line.algorithms as alg  # noqa: E402
from full_exp_line.experiments import build_problem, default_params, default_specs  # noqa: E402


PROBLEM_ID = "s1_restoration_stress_maxloss"
OUTPUT_ROOT = Path(__file__).resolve().parent / "stress_case_try_20260531"


SCENARIOS = {
    "current_stress_loose": {
        "candidate_strategy": "current_main",
        "method": "hybrid_line_armijo",
    },
    "legacy_stress_loose": {
        "candidate_strategy": "legacy_three_candidate",
        "method": "hybrid_line_armijo",
    },
    "current_only_stress_loose": {
        "candidate_strategy": "current_cell_only",
        "method": "hybrid_line_armijo",
    },
}


def _stress_params():
    return replace(
        default_params("paper"),
        max_outer=2000,
        max_inner=20000,
        time_limit=300.0,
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


def _problem_spec():
    specs = {spec.problem_id: spec for spec in default_specs("paper")}
    return specs[PROBLEM_ID]


def _patch_candidates(strategy: str):
    original = alg.candidate_projectors

    if strategy == "legacy_three_candidate":

        def legacy(problem, w, lam, **_kwargs):
            yield from alg.legacy_candidate_projectors(problem, w, lam)

        alg.candidate_projectors = legacy
    elif strategy == "current_cell_only":

        def current_only(problem, w, lam, **_kwargs):
            yield ("current_only", problem.project_lambda(lam + problem.losses(w)))

        alg.candidate_projectors = current_only
    elif strategy != "current_main":
        raise ValueError(f"unknown candidate strategy: {strategy}")

    return original


def _summarize_trace(trace: pd.DataFrame, scenario: str, method: str, elapsed: float) -> dict[str, object]:
    final = trace.iloc[-1]
    events = trace["event_type"].value_counts().to_dict()
    pieces = (
        trace["candidate_piece"]
        .dropna()
        .astype(str)
        .loc[lambda s: s.ne("")]
        .value_counts()
        .head(5)
        .to_dict()
        if "candidate_piece" in trace.columns
        else {}
    )
    return {
        "scenario": scenario,
        "method": method,
        "success": bool((trace["event_type"] == "STOP").any()),
        "final_residual": float(final["residual_norm"]),
        "min_residual": float(pd.to_numeric(trace["residual_norm"], errors="coerce").min()),
        "final_event": final["event_type"],
        "termination_reason": final.get("termination_reason", ""),
        "outer_iterations": int(pd.to_numeric(trace["k"], errors="coerce").max()),
        "total_time": float(pd.to_numeric(trace["cum_time_sec"], errors="coerce").max()),
        "wall_time": elapsed,
        "ssn_full": int(events.get("SSN_FULL", 0)),
        "ls_first": int(events.get("LS_FIRST", 0)),
        "ls_backtrack": int(events.get("LS_BACKTRACK", 0)),
        "eg_fallback": int(events.get("EG_FALLBACK", 0)),
        "fail_rows": int(events.get("FAIL", 0)),
        "top_candidate_pieces": json.dumps(pieces, sort_keys=True),
    }


def _refresh_combined_outputs(output_root: Path) -> None:
    raw_dir = output_root / "results" / "raw"
    trace_files = sorted(raw_dir.glob("*/*_trace.csv"))
    summary_files = sorted(
        path
        for path in (output_root / "results" / "summary").glob("*_summary.csv")
        if path.name != "stress_case_summary.csv"
    )
    if not trace_files:
        return
    traces = pd.concat((pd.read_csv(path) for path in trace_files), ignore_index=True)
    summaries = pd.concat((pd.read_csv(path) for path in summary_files), ignore_index=True)
    traces.to_csv(raw_dir / "stress_case_combined_traces.csv", index=False)
    summaries.to_csv(output_root / "results" / "summary" / "stress_case_summary.csv", index=False)

    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for scenario, group in traces.groupby("scenario", sort=False):
        group = group.sort_values("k")
        xs = pd.to_numeric(group["k"], errors="coerce")
        ys = pd.to_numeric(group["residual_norm"], errors="coerce").clip(lower=1e-16)
        ax.plot(xs, ys, linewidth=1.3, label=scenario)
    ax.axhline(1e-12, color="0.35", linestyle=":", linewidth=0.9)
    ax.set_yscale("log")
    ax.set_xlabel("Outer iteration")
    ax.set_ylabel("||R(z_k)||")
    ax.grid(True, which="major", color="0.88", linewidth=0.6)
    ax.grid(True, which="minor", color="0.93", linewidth=0.35)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "stress_case_try_convergence.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "stress_case_try_convergence.pdf", bbox_inches="tight")
    plt.close(fig)


def run_scenario(scenario: str) -> dict[str, object]:
    config = SCENARIOS[scenario]
    output_root = OUTPUT_ROOT
    output_root.mkdir(parents=True, exist_ok=True)
    spec = _problem_spec()
    problem = build_problem(spec)
    params = _stress_params()
    method = config["method"]
    strategy = config["candidate_strategy"]

    original_candidates = _patch_candidates(strategy)
    start = perf_counter()
    try:
        rows = alg.run_method(problem, method, params, output_root / "profiles" / scenario)
    finally:
        alg.candidate_projectors = original_candidates
    elapsed = perf_counter() - start

    for row in rows:
        row["scenario"] = scenario
        row["candidate_strategy"] = strategy
        row["suite"] = "stress_case_try_20260531"

    trace = pd.DataFrame(rows)
    raw_dir = output_root / "results" / "raw" / scenario
    summary_dir = output_root / "results" / "summary"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    trace_path = raw_dir / f"{scenario}_trace.csv"
    trace.to_csv(trace_path, index=False)

    summary = _summarize_trace(trace, scenario, method, elapsed)
    pd.DataFrame([summary]).to_csv(summary_dir / f"{scenario}_summary.csv", index=False)

    run_config = {
        "problem_id": PROBLEM_ID,
        "scenario": scenario,
        "method": method,
        "candidate_strategy": strategy,
        "params": params.__dict__,
        "trace_path": str(trace_path),
    }
    (raw_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    _refresh_combined_outputs(output_root)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        choices=sorted(SCENARIOS),
        default="current_stress_loose",
    )
    args = parser.parse_args()
    summary = run_scenario(args.scenario)
    print(pd.DataFrame([summary]).to_string(index=False))
    print(f"Output: {OUTPUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
