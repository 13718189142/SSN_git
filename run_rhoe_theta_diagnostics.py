"""rho_E sweep comparing adaptive theta with a fixed-theta variant.

The experiment is intentionally compact: one hard near-tie top-5% problem,
Hybrid-line-fixed only, and rho_E values closer to one.  It answers whether
weaker EG macro reductions help once SSN line-search acceptance is already
relaxed with rho_N=0.9 and the forcing floor is enabled.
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
from full_exp_line.experiments import METHOD_LABELS, _update_objective_gaps, build_problem
from full_exp_line.plotting import set_science_style
from full_exp_line.run_neartie_diagnostics import focus_spec, summarize_case


METHOD = "hybrid_line_fixed"
RHO_E_VALUES = (0.5, 0.8, 0.9, 0.95)
FIXED_THETA = 10.0


def base_params() -> AlgorithmParams:
    return AlgorithmParams(
        max_outer=60,
        max_inner=0,
        time_limit=75.0,
        tol=1e-12,
        rho_E=0.5,
        rho_N=0.9,
        eta_N=1.0,
        forcing_abs_floor=1e-12,
        compat_abs_tol=1e-12,
        eg_stagnation_window=500,
        eg_stagnation_rtol=1e-10,
        eg_stagnation_atol=1e-16,
        profile_limit_per_run=1,
    )


def cases() -> list[tuple[str, AlgorithmParams]]:
    base = base_params()
    out: list[tuple[str, AlgorithmParams]] = []
    for rho_e in RHO_E_VALUES:
        suffix = f"rhoE_{rho_e:g}".replace(".", "p")
        adaptive = replace(base, rho_E=float(rho_e), use_adaptive_theta=True)
        fixed = replace(
            base,
            rho_E=float(rho_e),
            use_adaptive_theta=False,
            mu_scale=FIXED_THETA,
            theta0=FIXED_THETA,
        )
        out.append((f"adaptive_{suffix}", adaptive))
        out.append((f"fixedTheta10_{suffix}", fixed))
    return out


def case_slug(text: str) -> str:
    return text.replace(".", "p").replace("-", "m").replace("+", "")


def run_case(label: str, params: AlgorithmParams, output_root: Path) -> list[dict[str, object]]:
    spec = focus_spec()
    problem = build_problem(spec)
    case_output = output_root / "case_outputs" / case_slug(label)
    rows = run_method(problem, METHOD, params, case_output)
    for row in rows:
        row["diagnostic_label"] = label
        row["theta_setting"] = "adaptive" if params.use_adaptive_theta else "fixed_theta_10"
        row["fixed_theta"] = np.nan if params.use_adaptive_theta else FIXED_THETA
        row["rho_E_setting"] = params.rho_E
        row["method_label"] = METHOD_LABELS.get(METHOD, METHOD)
        row["suite"] = "rhoe_theta_diagnostics"
    return rows


def make_summary(traces: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, group in traces.groupby(["diagnostic_label", "problem_id", "method"], sort=False):
        item = summarize_case(group)
        final = group.sort_values(["cum_time_sec", "k"]).iloc[-1]
        active = group[group["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK"])]
        item.update(
            {
                "theta_setting": final.get("theta_setting", ""),
                "fixed_theta": final.get("fixed_theta", np.nan),
                "rho_E_setting": float(final.get("rho_E_setting", np.nan)),
                "fraction_eg_fallback": float(active["event_type"].eq("EG_FALLBACK").mean()) if len(active) else np.nan,
                "fraction_backtracked_ls": float(active["event_type"].eq("LS_BACKTRACK").mean()) if len(active) else np.nan,
                "fraction_full_or_first_ls": float(active["event_type"].isin(["SSN_FULL", "LS_FIRST"]).mean()) if len(active) else np.nan,
                "median_mu_k": float(pd.to_numeric(active.get("mu_k"), errors="coerce").median()) if len(active) else np.nan,
            }
        )
        rows.append(item)
    cols = [
        "diagnostic_label",
        "theta_setting",
        "fixed_theta",
        "rho_E_setting",
        "success",
        "final_residual",
        "termination_reason",
        "outer_steps",
        "eg_blocks",
        "eg_success",
        "eg_stagnation",
        "eg_time_limit",
        "total_eg_inner",
        "line_backtracks",
        "full_or_first",
        "fraction_full_or_first_ls",
        "fraction_backtracked_ls",
        "fraction_eg_fallback",
        "effective_forcing_fail_rows",
        "forcing_floor_active_rows",
        "max_effective_forcing_ratio",
        "max_theta_k",
        "median_mu_k",
    ]
    return pd.DataFrame(rows)[cols].sort_values(["theta_setting", "rho_E_setting"])


def _plot_final_residual(summary: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.05))
    df = summary.sort_values(["rho_E_setting", "theta_setting"]).copy()
    x = np.arange(len(df))
    labels = [
        f"{row.theta_setting}\n" + rf"$\rho_E={row.rho_E_setting:g}$"
        for row in df.itertuples(index=False)
    ]
    colors = np.where(df["success"].astype(bool), "#009E73", "#D55E00")
    values = np.log10(np.maximum(df["final_residual"].astype(float), np.finfo(float).tiny))
    ax.bar(x, values, color=colors, width=0.7)
    ax.axhline(-12.0, color="#555555", linewidth=0.85, linestyle=(0, (3, 2)))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel(r"$\log_{10}$ final residual")
    ax.set_title(r"Near-tie top-5%: fixed $\theta=10$ versus adaptive $\theta$")
    ax.grid(True, axis="y", color="#DDDDDD", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "rhoe_theta_final_residual.png", dpi=300)
    fig.savefig(fig_dir / "rhoe_theta_final_residual.pdf")
    plt.close(fig)


def _plot_convergence(traces: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.19, top=0.82, wspace=0.12)
    colors = {0.5: "#0072B2", 0.8: "#009E73", 0.9: "#E69F00", 0.95: "#CC79A7"}
    styles = {"adaptive": "-", "fixed_theta_10": "--"}
    for ax, theta_setting in zip(axes, ["adaptive", "fixed_theta_10"]):
        subset = traces[traces["theta_setting"].astype(str).eq(theta_setting)]
        for label, group in subset.groupby("diagnostic_label", sort=False):
            active = group[group["event_type"].isin(["INIT", "SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK", "STOP", "FAIL"])].sort_values("k")
            rho_e = float(active["rho_E_setting"].dropna().iloc[-1])
            residual = np.maximum(pd.to_numeric(active["residual_norm"], errors="coerce"), np.finfo(float).tiny)
            ax.plot(
                pd.to_numeric(active["k"], errors="coerce"),
                residual,
                color=colors.get(rho_e, "#333333"),
                linestyle=styles[theta_setting],
                linewidth=1.1,
                marker="o",
                markersize=2.1,
                label=rf"$\rho_E={rho_e:g}$",
            )
        ax.axhline(1e-12, color="#555555", linewidth=0.85, linestyle=(0, (3, 2)))
        ax.set_yscale("log")
        ax.set_xlabel("Outer iteration")
        ax.set_title("adaptive theta" if theta_setting == "adaptive" else r"fixed $\theta=10$")
        ax.grid(True, which="both", color="#DDDDDD", linewidth=0.5)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel(r"$\|R(z_k)\|$")
    fig.suptitle(r"Effect of $\rho_E$ on near-tie convergence", fontsize=9)
    fig.savefig(fig_dir / "rhoe_theta_convergence.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(fig_dir / "rhoe_theta_convergence.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _plot_event_mix(summary: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = summary.sort_values(["rho_E_setting", "theta_setting"]).copy()
    x = np.arange(len(df))
    labels = [
        f"{row.theta_setting}\n" + rf"$\rho_E={row.rho_E_setting:g}$"
        for row in df.itertuples(index=False)
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    bottom = np.zeros(len(df))
    pieces = [
        ("fraction_full_or_first_ls", "#0072B2", "full/first LS"),
        ("fraction_backtracked_ls", "#E69F00", "backtracked LS"),
        ("fraction_eg_fallback", "#4D4D4D", "EG fallback"),
    ]
    for col, color, label in pieces:
        values = df[col].to_numpy(dtype=float)
        ax.bar(x, values, bottom=bottom, color=color, label=label, width=0.7)
        bottom += values
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Fraction of outer steps")
    ax.set_title(r"Event mix as $\rho_E$ changes")
    ax.legend(frameon=False, ncol=3, fontsize=7)
    ax.grid(True, axis="y", color="#DDDDDD", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "rhoe_theta_event_mix.png", dpi=300)
    fig.savefig(fig_dir / "rhoe_theta_event_mix.pdf")
    plt.close(fig)


def plot_results(traces: pd.DataFrame, summary: pd.DataFrame, output_root: Path) -> None:
    _plot_final_residual(summary, output_root)
    _plot_convergence(traces, output_root)
    _plot_event_mix(summary, output_root)


def main() -> int:
    output_root = Path("full_exp_line/rhoe_theta_diagnostics").resolve()
    raw_dir = output_root / "results" / "raw"
    summary_dir = output_root / "results" / "summary"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    trace_path = raw_dir / "rhoe_theta_traces.csv"
    rows: list[dict[str, object]] = []
    completed: set[str] = set()
    if trace_path.exists():
        existing = pd.read_csv(trace_path)
        rows = existing.to_dict("records")
        completed = set(existing["diagnostic_label"].astype(str).dropna().unique())

    for label, params in cases():
        if label in completed:
            continue
        rows.extend(run_case(label, params, output_root))
        _update_objective_gaps(rows)
        traces_partial = pd.DataFrame(rows)
        traces_partial.to_csv(trace_path, index=False)
        make_summary(traces_partial).to_csv(summary_dir / "rhoe_theta_summary.csv", index=False)

    _update_objective_gaps(rows)
    traces = pd.DataFrame(rows)
    traces.to_csv(trace_path, index=False)
    summary = make_summary(traces)
    summary.to_csv(summary_dir / "rhoe_theta_summary.csv", index=False)
    plot_results(traces, summary, output_root)
    elapsed = perf_counter() - start
    config = {
        "suite": "rhoe_theta_diagnostics",
        "elapsed_seconds": elapsed,
        "method": METHOD,
        "rho_E_values": list(RHO_E_VALUES),
        "fixed_theta": FIXED_THETA,
        "base_params": base_params().__dict__,
        "cases": [{"label": label, "params": params.__dict__} for label, params in cases()],
        "notes": [
            "max_inner <= 0 removes the fixed EG inner-iteration cap; time and stagnation guards remain active.",
            "forcing_abs_floor=1e-12 and rho_N=0.9 follow current project defaults.",
        ],
    }
    (output_root / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output_root / "manifest.json").write_text(
        json.dumps({"elapsed_seconds": elapsed, "rows": int(len(traces)), "output_root": str(output_root)}, indent=2),
        encoding="utf-8",
    )
    print(f"Done: {output_root}")
    print(
        summary[
            [
                "diagnostic_label",
                "theta_setting",
                "rho_E_setting",
                "success",
                "final_residual",
                "outer_steps",
                "eg_success",
                "eg_stagnation",
                "total_eg_inner",
            ]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
