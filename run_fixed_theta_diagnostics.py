"""Fixed-theta diagnostics for Hybrid-full and Hybrid-line-fixed."""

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
from full_exp_line.plotting import METHOD_COLORS, set_science_style
from full_exp_line.tables import main_performance_table


METHODS = ("hybrid_full", "hybrid_line_fixed")
THETA_VALUES = (0.1, 1.0, 10.0, 100.0, 1000.0)


def specs() -> list[ProblemSpec]:
    return [
        ProblemSpec(
            "s1_tie_tau_1em10",
            "S1-tie",
            "squared",
            90,
            10,
            21,
            "topk",
            0.10,
            kappa=100.0,
            outlier_or_flip=0.05,
            tau_tie=1e-10,
            methods=METHODS,
        ),
        ProblemSpec(
            "s1_scale_n100_d10",
            "S1-scale",
            "squared",
            100,
            10,
            31,
            "exp_decay",
            5.0,
            kappa=10.0,
            tau_tie=1e-6,
            methods=METHODS,
        ),
    ]


def base_params() -> AlgorithmParams:
    return AlgorithmParams(
        max_outer=160,
        max_inner=2000,
        time_limit=120.0,
        tol=1e-12,
        rho_E=0.5,
        rho_N=0.9,
        eta_N=1.0,
        forcing_abs_floor=1e-12,
        compat_abs_tol=1e-12,
        profile_limit_per_run=1,
    )


def cases() -> list[tuple[str, AlgorithmParams]]:
    base = base_params()
    out = [("adaptive", base)]
    for theta in THETA_VALUES:
        label = f"fixed_theta_{theta:g}".replace(".", "p")
        out.append((label, replace(base, use_adaptive_theta=False, mu_scale=float(theta), theta0=float(theta))))
    return out


def case_slug(text: str) -> str:
    return text.replace(".", "p").replace("-", "m").replace("+", "")


def run_case(spec: ProblemSpec, method: str, label: str, params: AlgorithmParams, output_root: Path) -> list[dict[str, object]]:
    problem = build_problem(spec)
    case_output = output_root / "case_outputs" / case_slug(spec.problem_id) / case_slug(method) / case_slug(label)
    rows = run_method(problem, method, params, case_output)
    for row in rows:
        row["diagnostic_label"] = label
        row["theta_setting"] = "adaptive" if params.use_adaptive_theta else "fixed"
        row["fixed_theta"] = np.nan if params.use_adaptive_theta else params.mu_scale
        row["method_label"] = METHOD_LABELS.get(method, method)
        row["suite"] = "fixed_theta_diagnostics"
    return rows


def summarize(traces: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (_, _, _), group in traces.groupby(["problem_id", "method", "diagnostic_label"], sort=False):
        perf = main_performance_table(group).iloc[0].to_dict()
        active = group[group["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK"])]
        final = group.sort_values(["cum_time_sec", "k"]).iloc[-1]
        tail = group[group["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK", "FAIL"])].sort_values("k").tail(12)
        residual_tail = pd.to_numeric(tail["residual_norm"], errors="coerce").dropna()
        if len(residual_tail) >= 2 and float(residual_tail.iloc[0]) > 0 and float(residual_tail.iloc[-1]) > 0:
            tail_log10_drop = float(np.log10(residual_tail.iloc[0]) - np.log10(residual_tail.iloc[-1]))
        else:
            tail_log10_drop = np.nan
        perf.update(
            {
                "diagnostic_label": final["diagnostic_label"],
                "theta_setting": final["theta_setting"],
                "fixed_theta": final["fixed_theta"],
                "tail_log10_drop_12": tail_log10_drop,
                "max_theta_k": float(pd.to_numeric(active.get("theta_k"), errors="coerce").max()) if not active.empty else np.nan,
                "median_mu_k": float(pd.to_numeric(active.get("mu_k"), errors="coerce").median()) if not active.empty else np.nan,
                "last_eg_status": str(active[active["event_type"].eq("EG_FALLBACK")]["eg_fallback_status"].dropna().iloc[-1])
                if (not active.empty and active["event_type"].eq("EG_FALLBACK").any())
                else "",
            }
        )
        rows.append(perf)
    cols = [
        "problem_id",
        "method",
        "method_label",
        "diagnostic_label",
        "theta_setting",
        "fixed_theta",
        "success",
        "final_residual",
        "outer_iterations",
        "total_time",
        "fraction_full_or_first_ls",
        "fraction_backtracked_ls",
        "fraction_eg_fallback",
        "eg_fallback_successes",
        "eg_fallback_max_inner",
        "eg_fallback_numerical_stagnation",
        "effective_forcing_fail_rows",
        "forcing_floor_active_rows",
        "max_effective_forcing_ratio",
        "max_theta_k",
        "median_mu_k",
        "tail_log10_drop_12",
        "last_eg_status",
    ]
    return pd.DataFrame(rows)[cols].sort_values(["problem_id", "method", "theta_setting", "fixed_theta"], na_position="first")


def plot_results(traces: pd.DataFrame, summary: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for problem_id, problem_summary in summary.groupby("problem_id", sort=False):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), sharey=True)
        fig.subplots_adjust(left=0.09, right=0.985, bottom=0.22, top=0.82, wspace=0.12)
        for ax, method in zip(axes, METHODS):
            method_summary = problem_summary[problem_summary["method"].eq(method)].copy()
            labels = method_summary["diagnostic_label"].astype(str).to_list()
            values = np.log10(np.maximum(method_summary["final_residual"].astype(float), np.finfo(float).tiny))
            colors = np.where(method_summary["success"].astype(bool), "#009E73", "#D55E00")
            x = np.arange(len(method_summary))
            ax.bar(x, values, color=colors, width=0.72)
            ax.axhline(-12.0, color="#555555", linewidth=0.8, linestyle=(0, (3, 2)))
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_title(METHOD_LABELS.get(method, method))
            ax.set_ylabel(r"$\log_{10}$ final residual")
            ax.grid(True, axis="y", color="#DDDDDD", linewidth=0.5)
        fig.suptitle(problem_id.replace("_", " "), fontsize=9)
        stem = f"fixed_theta_summary_{case_slug(problem_id)}"
        fig.savefig(fig_dir / f"{stem}.png", dpi=320, bbox_inches="tight", pad_inches=0.05)
        fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)

    for problem_id, problem_traces in traces.groupby("problem_id", sort=False):
        fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.85), sharey=True)
        fig.subplots_adjust(left=0.09, right=0.985, bottom=0.18, top=0.82, wspace=0.12)
        for ax, method in zip(axes, METHODS):
            method_traces = problem_traces[problem_traces["method"].eq(method)]
            for label, group in method_traces.groupby("diagnostic_label", sort=False):
                active = group[group["event_type"].isin(["INIT", "SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK", "STOP", "FAIL"])].sort_values("k")
                residual = np.maximum(pd.to_numeric(active["residual_norm"], errors="coerce"), np.finfo(float).tiny)
                style = "-" if label == "adaptive" else "--"
                color = METHOD_COLORS.get(method, "#333333") if label == "adaptive" else None
                ax.plot(active["k"], residual, linestyle=style, linewidth=1.0, color=color, label=str(label))
            ax.axhline(1e-12, color="#555555", linewidth=0.8, linestyle=(0, (3, 2)))
            ax.set_yscale("log")
            ax.set_xlabel("Outer iteration")
            ax.set_title(METHOD_LABELS.get(method, method))
            ax.grid(True, which="both", color="#DDDDDD", linewidth=0.5)
        axes[0].set_ylabel(r"$\|R(z_k)\|$")
        axes[1].legend(frameon=False, fontsize=6, ncol=1)
        fig.suptitle(problem_id.replace("_", " "), fontsize=9)
        stem = f"fixed_theta_convergence_{case_slug(problem_id)}"
        fig.savefig(fig_dir / f"{stem}.png", dpi=320, bbox_inches="tight", pad_inches=0.05)
        fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)


def main() -> int:
    output_root = Path("full_exp_line/fixed_theta_diagnostics").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    all_rows: list[dict[str, object]] = []
    for spec in specs():
        for method in METHODS:
            for label, params in cases():
                all_rows.extend(run_case(spec, method, label, params, output_root))
                _update_objective_gaps(all_rows)
                traces = pd.DataFrame(all_rows)
                raw_dir = output_root / "results" / "raw"
                summary_dir = output_root / "results" / "summary"
                raw_dir.mkdir(parents=True, exist_ok=True)
                summary_dir.mkdir(parents=True, exist_ok=True)
                traces.to_csv(raw_dir / "fixed_theta_traces.csv", index=False)
                summarize(traces).to_csv(summary_dir / "fixed_theta_summary.csv", index=False)

    _update_objective_gaps(all_rows)
    traces = pd.DataFrame(all_rows)
    raw_dir = output_root / "results" / "raw"
    summary_dir = output_root / "results" / "summary"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    traces.to_csv(raw_dir / "fixed_theta_traces.csv", index=False)
    summary = summarize(traces)
    summary.to_csv(summary_dir / "fixed_theta_summary.csv", index=False)
    plot_results(traces, summary, output_root)

    elapsed = perf_counter() - start
    config = {
        "suite": "fixed_theta_diagnostics",
        "elapsed_seconds": elapsed,
        "methods": list(METHODS),
        "theta_values": list(THETA_VALUES),
        "baseline": "adaptive",
        "params_base": base_params().__dict__,
        "problem_count": len(specs()),
    }
    (output_root / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output_root / "manifest.json").write_text(
        json.dumps({"elapsed_seconds": elapsed, "rows": int(len(traces)), "output_root": str(output_root)}, indent=2),
        encoding="utf-8",
    )
    print(f"Done: {output_root}")
    print(summary[["problem_id", "method", "diagnostic_label", "success", "final_residual", "outer_iterations", "last_eg_status"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
