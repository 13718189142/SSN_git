"""Small diagnostics for the hard near-tie top-5% experiment.

This script intentionally runs compact sweeps only.  It is meant to separate
EG budget effects from terminal numerical issues around the near-tie top-k
cutoff case.
"""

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
from full_exp_line.tables import write_all_tables


METHODS = ("eg_only", "hybrid_full", "hybrid_line_fixed", "hybrid_line_armijo")


def focus_spec() -> ProblemSpec:
    return ProblemSpec(
        "s0_squared_neartie_top05",
        "S0-neartie",
        "squared",
        70,
        8,
        12,
        "topk",
        0.05,
        kappa=100.0,
        outlier_or_flip=0.05,
        tau_tie=1e-10,
        methods=METHODS,
    )


def base_params() -> AlgorithmParams:
    return AlgorithmParams(
        max_outer=45,
        max_inner=0,
        time_limit=75.0,
        tol=1e-12,
        rho_E=0.5,
        rho_N=0.9,
        forcing_abs_floor=1e-12,
        eg_stagnation_window=500,
        eg_stagnation_rtol=1e-10,
        eg_stagnation_atol=1e-16,
        profile_limit_per_run=3,
    )


def variant_params() -> list[tuple[str, AlgorithmParams]]:
    base = base_params()
    return [
        ("finite_inner_3000", replace(base, max_inner=3000, time_limit=45.0)),
        ("unbounded_default", base),
        ("unbounded_loose_stagnation", replace(base, eg_stagnation_window=3000, eg_stagnation_rtol=1e-12)),
        ("rhoE_0p8", replace(base, rho_E=0.8)),
        ("rhoE_0p9", replace(base, rho_E=0.9)),
        ("etaN_1e4", replace(base, eta_N=1e4)),
        ("etaN_1e8", replace(base, eta_N=1e8)),
        ("thetaMax_100", replace(base, theta_max=100.0)),
        ("thetaMax_10", replace(base, theta_max=10.0)),
        ("compatAbs_1e10", replace(base, compat_abs_tol=1e-10)),
        ("rhoN_0p95", replace(base, rho_N=0.95)),
        ("combo_rhoE09_eta1e8_theta100", replace(base, rho_E=0.9, eta_N=1e8, theta_max=100.0)),
        ("combo_rhoE09_eta1e8_theta10", replace(base, rho_E=0.9, eta_N=1e8, theta_max=10.0)),
    ]


def lateral_specs() -> list[ProblemSpec]:
    specs: list[ProblemSpec] = []
    for seed in [12, 71, 72, 73]:
        specs.append(
            ProblemSpec(
                f"neartie_top05_seed{seed}",
                "S0-neartie-seed",
                "squared",
                70,
                8,
                seed,
                "topk",
                0.05,
                kappa=100.0,
                outlier_or_flip=0.05,
                tau_tie=1e-10,
                methods=("hybrid_line_fixed",),
            )
        )
    for tau in [0.0, 1e-12, 1e-10, 1e-8, 1e-6]:
        specs.append(
            ProblemSpec(
                f"neartie_top05_tau_{tau:.0e}".replace("-", "m"),
                "S0-neartie-tau",
                "squared",
                70,
                8,
                12,
                "topk",
                0.05,
                kappa=100.0,
                outlier_or_flip=0.05,
                tau_tie=tau,
                methods=("hybrid_line_fixed",),
            )
        )
    for frac in [0.02, 0.05, 0.10, 0.20]:
        specs.append(
            ProblemSpec(
                f"neartie_top{int(frac * 100):02d}",
                "S0-neartie-topfrac",
                "squared",
                70,
                8,
                12,
                "topk",
                frac,
                kappa=100.0,
                outlier_or_flip=0.05,
                tau_tie=1e-10,
                methods=("hybrid_line_fixed",),
            )
        )
    return specs


def _write_trace(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def run_one(spec: ProblemSpec, method: str, params: AlgorithmParams, output_root: Path, label: str) -> list[dict[str, object]]:
    problem = build_problem(spec)
    rows = run_method(problem, method, params, output_root)
    for row in rows:
        row["method_label"] = METHOD_LABELS.get(method, method)
        row["diagnostic_label"] = label
        row["suite"] = "near_tie_top05_diagnostics"
    return rows


def summarize_case(group: pd.DataFrame) -> dict[str, object]:
    final = group.sort_values(["cum_time_sec", "k"]).iloc[-1]
    active = group[group["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK"])]
    eg = active[active["event_type"] == "EG_FALLBACK"]
    statuses = eg.get("eg_fallback_status", pd.Series(dtype=object)).astype(str)
    linear = pd.to_numeric(active.get("linear_forcing_ratio"), errors="coerce")
    linear_eff = pd.to_numeric(active.get("linear_forcing_effective_ratio"), errors="coerce")
    floor_active = active.get("forcing_floor_active", pd.Series(dtype=object)).astype(str).str.lower().isin(["true", "1"])
    theta = pd.to_numeric(active.get("theta_k"), errors="coerce")
    compat_eff = pd.to_numeric(active.get("compat_effective_ratio"), errors="coerce")
    return {
        "diagnostic_label": final["diagnostic_label"],
        "problem_id": final["problem_id"],
        "method": final["method"],
        "success": bool(float(final["residual_norm"]) <= float(final.get("target_residual", 1e-12))),
        "final_residual": float(final["residual_norm"]),
        "termination_reason": final.get("termination_reason", ""),
        "outer_steps": int(len(active)),
        "eg_blocks": int(len(eg)),
        "eg_success": int(statuses.eq("EG_FALLBACK_SUCCESS").sum()),
        "eg_max_inner": int(statuses.eq("EG_FALLBACK_MAX_INNER").sum()),
        "eg_stagnation": int(statuses.eq("EG_FALLBACK_NUMERICAL_STAGNATION").sum()),
        "eg_time_limit": int(statuses.eq("EG_FALLBACK_TIME_LIMIT").sum()),
        "total_eg_inner": int(pd.to_numeric(active.get("eg_inner_iters"), errors="coerce").fillna(0).sum()),
        "line_backtracks": int(active["event_type"].eq("LS_BACKTRACK").sum()),
        "full_or_first": int(active["event_type"].isin(["SSN_FULL", "LS_FIRST"]).sum()),
        "forcing_fail_rows": int((linear > 1.0).sum()),
        "max_linear_forcing_ratio": float(linear.max()) if linear.notna().any() else np.nan,
        "median_linear_forcing_ratio": float(linear.median()) if linear.notna().any() else np.nan,
        "effective_forcing_fail_rows": int((linear_eff > 1.0).sum()),
        "max_effective_forcing_ratio": float(linear_eff.max()) if linear_eff.notna().any() else np.nan,
        "forcing_floor_active_rows": int(floor_active.sum()),
        "max_theta_k": float(theta.max()) if theta.notna().any() else np.nan,
        "median_effective_compat": float(compat_eff.median()) if compat_eff.notna().any() else np.nan,
    }


def make_summary(traces: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (_, _, _), group in traces.groupby(["diagnostic_label", "problem_id", "method"], sort=False):
        rows.append(summarize_case(group))
    return pd.DataFrame(rows)


def _plot_final_residual(summary: pd.DataFrame, output_root: Path, stem: str, title: str) -> None:
    output_root.joinpath("figures").mkdir(parents=True, exist_ok=True)
    df = summary.copy()
    df["log_residual"] = np.log10(np.maximum(df["final_residual"].astype(float), np.finfo(float).tiny))
    labels = df["diagnostic_label"].astype(str) + "\n" + df["method"].astype(str)
    fig, ax = plt.subplots(figsize=(max(7.0, 0.42 * len(df)), 3.6))
    colors = np.where(df["success"], "#009E73", "#D55E00")
    ax.bar(np.arange(len(df)), df["log_residual"], color=colors)
    ax.axhline(-12.0, color="#555555", linewidth=0.9, linestyle=(0, (3, 2)))
    ax.set_xticks(np.arange(len(df)))
    ax.set_xticklabels(labels, rotation=65, ha="right", fontsize=6)
    ax.set_ylabel(r"$\log_{10}$ final residual")
    ax.set_title(title)
    ax.grid(True, axis="y", color="#DDDDDD", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(output_root / "figures" / f"{stem}.png", dpi=260)
    fig.savefig(output_root / "figures" / f"{stem}.pdf")
    plt.close(fig)


def _plot_status_counts(summary: pd.DataFrame, output_root: Path, stem: str, title: str) -> None:
    cols = ["eg_success", "eg_max_inner", "eg_stagnation", "eg_time_limit"]
    colors = ["#009E73", "#D55E00", "#CC79A7", "#4D4D4D"]
    labels = ["success", "max inner", "stagnation", "time"]
    df = summary.copy()
    xlabels = df["diagnostic_label"].astype(str) + "\n" + df["method"].astype(str)
    x = np.arange(len(df))
    bottom = np.zeros(len(df))
    fig, ax = plt.subplots(figsize=(max(7.0, 0.42 * len(df)), 3.4))
    for col, color, label in zip(cols, colors, labels):
        vals = df[col].to_numpy(dtype=float)
        ax.bar(x, vals, bottom=bottom, color=color, label=label)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=65, ha="right", fontsize=6)
    ax.set_ylabel("EG macro blocks")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=4, fontsize=7)
    ax.grid(True, axis="y", color="#DDDDDD", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(output_root / "figures" / f"{stem}.png", dpi=260)
    fig.savefig(output_root / "figures" / f"{stem}.pdf")
    plt.close(fig)


def _plot_convergence(traces: pd.DataFrame, output_root: Path, stem: str, title: str, labels: list[str]) -> None:
    output_root.joinpath("figures").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 3.7))
    for label in labels:
        group = traces[traces["diagnostic_label"].eq(label)].sort_values(["method", "k", "cum_time_sec"])
        for method, method_group in group.groupby("method", sort=False):
            ax.plot(
                method_group["k"],
                np.maximum(pd.to_numeric(method_group["residual_norm"], errors="coerce"), np.finfo(float).tiny),
                marker="o",
                markersize=2.2,
                linewidth=0.9,
                label=f"{label} / {method}",
            )
    ax.axhline(1e-12, color="#555555", linewidth=0.9, linestyle=(0, (3, 2)))
    ax.set_yscale("log")
    ax.set_xlabel("Outer iteration")
    ax.set_ylabel(r"$\|R(z_k)\|$")
    ax.set_title(title)
    ax.grid(True, which="both", color="#DDDDDD", linewidth=0.5)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(output_root / "figures" / f"{stem}.png", dpi=260)
    fig.savefig(output_root / "figures" / f"{stem}.pdf")
    plt.close(fig)


def run_focus_sweep(output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    trace_path = output_root / "results" / "raw" / "focus_traces.csv"
    if trace_path.exists():
        traces = pd.read_csv(trace_path)
        summary = make_summary(traces)
        output_root.joinpath("results", "summary").mkdir(parents=True, exist_ok=True)
        summary.to_csv(output_root / "results" / "summary" / "focus_variant_summary.csv", index=False)
        _plot_final_residual(summary, output_root, "focus_final_residual", "Near-tie top-5% parameter sweep")
        _plot_status_counts(summary, output_root, "focus_eg_status", "EG fallback status by parameter setting")
        interesting = [
            "method_baseline_hybrid_line_fixed",
            "rhoE_0p9",
            "etaN_1e8",
            "combo_rhoE09_eta1e8_theta100",
        ]
        _plot_convergence(traces, output_root, "focus_convergence_selected", "Selected near-tie convergence curves", interesting)
        return traces, summary
    rows: list[dict[str, object]] = []
    spec = focus_spec()
    output_root.joinpath("results", "raw", "focus").mkdir(parents=True, exist_ok=True)
    output_root.joinpath("results", "summary").mkdir(parents=True, exist_ok=True)
    method_sweep = ["hybrid_line_fixed"]
    for method in METHODS:
        rows.extend(run_one(spec, method, base_params(), output_root, f"method_baseline_{method}"))
    for label, params in variant_params():
        for method in method_sweep:
            rows.extend(run_one(spec, method, params, output_root, label))
    _update_objective_gaps(rows)
    traces = pd.DataFrame(rows)
    _write_trace(output_root / "results" / "raw" / "focus_traces.csv", rows)
    summary = make_summary(traces)
    summary.to_csv(output_root / "results" / "summary" / "focus_variant_summary.csv", index=False)
    _plot_final_residual(summary, output_root, "focus_final_residual", "Near-tie top-5% parameter sweep")
    _plot_status_counts(summary, output_root, "focus_eg_status", "EG fallback status by parameter setting")
    interesting = [
        "method_baseline_hybrid_line_fixed",
        "rhoE_0p9",
        "etaN_1e8",
        "combo_rhoE09_eta1e8_theta100",
    ]
    _plot_convergence(traces, output_root, "focus_convergence_selected", "Selected near-tie convergence curves", interesting)
    return traces, summary


def run_lateral_sweep(output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    trace_path = output_root / "results" / "raw" / "lateral_traces.csv"
    if trace_path.exists():
        traces = pd.read_csv(trace_path)
        summary = make_summary(traces)
        output_root.joinpath("results", "summary").mkdir(parents=True, exist_ok=True)
        summary.to_csv(output_root / "results" / "summary" / "lateral_summary.csv", index=False)
        _plot_final_residual(summary, output_root, "lateral_final_residual", "Near-tie generalization sweep")
        _plot_status_counts(summary, output_root, "lateral_eg_status", "Near-tie generalization EG status")
        return traces, summary
    rows: list[dict[str, object]] = []
    output_root.joinpath("results", "summary").mkdir(parents=True, exist_ok=True)
    settings = [
        ("base", base_params()),
        ("rhoE09_eta1e8_theta100", replace(base_params(), rho_E=0.9, eta_N=1e8, theta_max=100.0)),
    ]
    for spec in lateral_specs():
        for label, params in settings:
            rows.extend(run_one(spec, "hybrid_line_fixed", params, output_root, label))
    _update_objective_gaps(rows)
    traces = pd.DataFrame(rows)
    _write_trace(output_root / "results" / "raw" / "lateral_traces.csv", rows)
    summary = make_summary(traces)
    summary.to_csv(output_root / "results" / "summary" / "lateral_summary.csv", index=False)
    _plot_final_residual(summary, output_root, "lateral_final_residual", "Near-tie generalization sweep")
    _plot_status_counts(summary, output_root, "lateral_eg_status", "Near-tie generalization EG status")
    return traces, summary


def main() -> int:
    output_root = Path("full_exp_line/near_tie_top05_diagnostics").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output_root.joinpath("results", "raw").mkdir(parents=True, exist_ok=True)
    output_root.joinpath("results", "summary").mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    focus_traces, focus_summary = run_focus_sweep(output_root)
    lateral_traces, lateral_summary = run_lateral_sweep(output_root)
    all_traces = pd.concat([focus_traces, lateral_traces], ignore_index=True)
    all_traces.to_csv(output_root / "results" / "raw" / "all_traces.csv", index=False)
    write_all_tables(output_root, all_traces, pd.DataFrame())
    elapsed = perf_counter() - start
    config = {
        "elapsed_seconds": elapsed,
        "base_params": base_params().__dict__,
        "focus_variants": [{"label": label, "params": params.__dict__} for label, params in variant_params()],
        "notes": [
            "max_inner <= 0 means no fixed EG inner-iteration cap",
            "time, nonfinite, and stagnation guards remain active",
        ],
    }
    (output_root / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "output_root": str(output_root),
                "elapsed_seconds": elapsed,
                "focus_rows": int(len(focus_traces)),
                "lateral_rows": int(len(lateral_traces)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Done: {output_root}")
    print("Focus summary:")
    print(
        focus_summary[
            [
                "diagnostic_label",
                "method",
                "success",
                "final_residual",
                "eg_success",
                "eg_max_inner",
                "eg_stagnation",
                "total_eg_inner",
                "forcing_fail_rows",
                "effective_forcing_fail_rows",
                "forcing_floor_active_rows",
                "max_theta_k",
            ]
        ].to_string(index=False)
    )
    print("Lateral summary:")
    print(
        lateral_summary[
            [
                "diagnostic_label",
                "problem_id",
                "success",
                "final_residual",
                "eg_success",
                "eg_stagnation",
                "forcing_fail_rows",
                "effective_forcing_fail_rows",
                "forcing_floor_active_rows",
                "max_theta_k",
            ]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
