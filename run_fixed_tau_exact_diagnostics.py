"""Fixed-mu/r residual diagnostics for dense-spectrum SSN trials."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from full_exp_line.algorithms import AlgorithmParams, run_method
from full_exp_line.losses import make_squared_loss
from full_exp_line.projection import normalize_spectrum
from full_exp_line.spectral import SpectralProblem


TAUS = [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0]
SELECTED_TAUS = [0.0, 1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0, 100.0]


@dataclass(frozen=True)
class FixedTauJob:
    size_label: str
    n: int
    d: int
    spectrum: str
    seed: int
    reg: float
    kappa: float
    tau_tie: float
    time_limit: float
    tau: float


def tau_key(tau: float) -> str:
    if tau == 0:
        return "tau_0"
    return "tau_" + ("%g" % tau).replace("-", "m").replace(".", "p")


def tau_label(tau: float) -> str:
    return "tau=0(mu_min)" if tau == 0 else f"tau={tau:g}"


def dense_exp_weights(n: int, theta_total: float = 5.0) -> np.ndarray:
    theta = theta_total / max(n - 1, 1)
    return normalize_spectrum(np.exp(-theta * np.arange(n, dtype=float)))


def dense_four_block_weights(n: int) -> np.ndarray:
    heights = np.array([4.0, 2.0, 1.0, 0.35], dtype=float)
    cuts = np.linspace(0, n, 5, dtype=int)
    weights = np.empty(n, dtype=float)
    for b in range(4):
        weights[cuts[b] : cuts[b + 1]] = heights[b]
    return normalize_spectrum(weights)


def dense_sigma(kind: str, n: int) -> np.ndarray:
    if kind == "dense_exp":
        return dense_exp_weights(n)
    if kind == "dense_four_block":
        return dense_four_block_weights(n)
    raise ValueError(f"unknown spectrum: {kind}")


def build_problem(job: FixedTauJob) -> SpectralProblem:
    loss, _ = make_squared_loss(
        job.n,
        job.d,
        job.seed,
        kappa=job.kappa,
        outlier_frac=0.0,
        tau_tie=job.tau_tie,
        reg=job.reg,
    )
    problem_id = f"dense_{job.size_label}_{job.spectrum}_seed{job.seed}"
    metadata: dict[str, Any] = {
        "stage": "fixed-tau-exact-diagnostic",
        "loss_type": "squared",
        "spectrum": job.spectrum,
        "size_label": job.size_label,
        "reg": job.reg,
        "kappa": job.kappa,
        "tau_tie": job.tau_tie,
        "tau": job.tau,
    }
    return SpectralProblem(problem_id, loss, dense_sigma(job.spectrum, job.n), job.seed, metadata)


def base_params(job: FixedTauJob) -> AlgorithmParams:
    return AlgorithmParams(
        max_outer=1200,
        max_inner=0,
        time_limit=job.time_limit,
        tol=1e-12,
        secondary_tol=1e-12,
        rho_E=0.5,
        rho_N=0.95,
        c_pi=10.0,
        eta_N=1.0,
        cg_rtol=1e-12,
        cg_atol=1e-14,
        forcing_abs_floor=1e-14,
        compat_abs_tol=1e-14,
        projector_tol=1e-12,
        max_projector_candidates=256,
        use_adaptive_theta=False,
        use_ssn0516_mu=False,
        mu_scale=float(job.tau),
        mu_min=1e-16,
        profile_limit_per_run=0,
        write_trial_log=True,
    )


def make_jobs(reg: float, large_n: int) -> list[FixedTauJob]:
    sizes = [
        ("small", 120, 20, 45.0),
        ("medium", 600, 50, 180.0),
        ("large", large_n, 50, 420.0 if large_n >= 3000 else 240.0),
    ]
    seeds = [7301, 7302, 7303]
    spectra = ["dense_exp", "dense_four_block"]
    return [
        FixedTauJob(
            size_label=size_label,
            n=n,
            d=d,
            spectrum=spectrum,
            seed=seed,
            reg=reg,
            kappa=10.0,
            tau_tie=1e-3,
            time_limit=time_limit,
            tau=tau,
        )
        for tau in TAUS
        for size_label, n, d, time_limit in sizes
        for spectrum in spectra
        for seed in seeds
    ]


def run_one(job_dict: dict[str, Any], output_root: str) -> dict[str, Any]:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    job = FixedTauJob(**job_dict)
    problem = build_problem(job)
    params = base_params(job)
    key = tau_key(job.tau)
    run_dir = Path(output_root) / "runs" / key / problem.problem_id
    rows = run_method(problem, "hybrid_full", params, run_dir)
    trace = pd.DataFrame(rows)
    trace["tau"] = job.tau
    trace["tau_key"] = key
    trace["tau_label"] = tau_label(job.tau)
    trace["size_label"] = job.size_label
    trace["dense_spectrum"] = job.spectrum
    trace_path = run_dir / "results" / "raw" / "trace.csv"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace.to_csv(trace_path, index=False)

    trial_path = run_dir / "results" / "raw" / "ssn_trial_log.csv"
    trial_rows = 0
    if trial_path.exists():
        trial = pd.read_csv(trial_path)
        trial["tau"] = job.tau
        trial["tau_key"] = key
        trial["tau_label"] = tau_label(job.tau)
        trial["size_label"] = job.size_label
        trial["dense_spectrum"] = job.spectrum
        trial.to_csv(trial_path, index=False)
        trial_rows = len(trial)

    final = trace.iloc[-1].to_dict() if len(trace) else {}
    best_series = pd.to_numeric(trace.get("best_residual_so_far", pd.Series(dtype=float)), errors="coerce")
    best = float(best_series.min()) if len(best_series.dropna()) else math.inf
    hit = trace[pd.to_numeric(trace["best_residual_so_far"], errors="coerce") <= 1e-12]
    time_to_target = float(hit["cum_time_sec"].iloc[0]) if len(hit) else math.nan
    return {
        **asdict(job),
        "tau_key": key,
        "tau_label": tau_label(job.tau),
        "problem_id": problem.problem_id,
        "trace_path": str(trace_path),
        "trial_path": str(trial_path) if trial_path.exists() else "",
        "trace_rows": int(len(trace)),
        "trial_rows": int(trial_rows),
        "best_residual": best,
        "success_1e12": bool(best <= 1e-12),
        "time_to_target": time_to_target,
        "final_residual": float(final.get("residual_norm", math.nan)),
        "final_event": str(final.get("event_type", "")),
        "termination_reason": str(final.get("termination_reason", "")),
    }


def read_outputs(output_root: Path, results: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_dir = output_root / "results" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    result_frame = pd.DataFrame(results)
    result_frame.to_csv(raw_dir / "fixed_tau_exact_run_summary.csv", index=False)

    traces = []
    trials = []
    for row in results:
        if row.get("trace_path") and Path(str(row["trace_path"])).exists():
            traces.append(pd.read_csv(str(row["trace_path"])))
        if row.get("trial_path") and Path(str(row["trial_path"])).exists():
            trials.append(pd.read_csv(str(row["trial_path"])))
    trace_frame = pd.concat(traces, ignore_index=True) if traces else pd.DataFrame()
    trial_frame = pd.concat(trials, ignore_index=True) if trials else pd.DataFrame()
    trace_frame.to_csv(raw_dir / "fixed_tau_exact_trace_rows.csv", index=False)
    trial_frame.to_csv(raw_dir / "fixed_tau_exact_trial_rows.csv", index=False)
    return result_frame, trace_frame, trial_frame


def positive_log10(values: pd.Series | np.ndarray) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    return np.log10(arr)


def summarize(result_frame: pd.DataFrame, trial_frame: pd.DataFrame, output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    rows = []
    for (key, tau, label), group in result_frame.groupby(["tau_key", "tau", "tau_label"], sort=False):
        times = pd.to_numeric(group["time_to_target"], errors="coerce").dropna()
        best = pd.to_numeric(group["best_residual"], errors="coerce")
        local = pd.DataFrame()
        if len(trial_frame):
            local = trial_frame[
                trial_frame["tau_key"].eq(key)
                & (pd.to_numeric(trial_frame["r_k"], errors="coerce") < 1e-4)
            ].copy()
        local_accepted = local[local.get("accepted", pd.Series(dtype=bool)).astype(bool)] if len(local) else pd.DataFrame()
        rows.append(
            {
                "tau_key": key,
                "tau": float(tau),
                "label": label,
                "success_1e12": int(group["success_1e12"].sum()),
                "total_cases": int(len(group)),
                "median_success_time_sec": float(times.median()) if len(times) else math.nan,
                "median_best_residual": float(best.median()) if len(best) else math.nan,
                "trace_rows_mean": float(pd.to_numeric(group["trace_rows"], errors="coerce").mean()),
                "local_trials": int(len(local)),
                "local_accepted": int(len(local_accepted)),
            }
        )
    summary = pd.DataFrame(rows).sort_values("tau")

    metric_rows = []
    for (key, tau, label), group in trial_frame.groupby(["tau_key", "tau", "tau_label"], sort=False):
        for frame_name, frame in [
            ("local_all_trials", group[pd.to_numeric(group["r_k"], errors="coerce") < 1e-4]),
            (
                "local_accepted",
                group[
                    (pd.to_numeric(group["r_k"], errors="coerce") < 1e-4)
                    & group["accepted"].astype(bool)
                ],
            ),
        ]:
            row: dict[str, Any] = {"tau_key": key, "tau": float(tau), "label": label, "frame": frame_name, "n": int(len(frame))}
            metric_cols = {
                "log_direction_over_r": "direction_over_r",
                "log_reg_linear_resid_over_r2": "regularized_linear_residual_over_r2_exact",
                "log_unreg_linear_resid_over_r2": "unregularized_linear_residual_over_r2",
                "log_compat_ratio": "compat_ratio",
                "log_restored_trial_quadratic_ratio": "restored_trial_quadratic_ratio",
                "log_residual_ratio_trial": "residual_ratio_trial",
                "mu_over_r": "mu_over_r",
            }
            for out_col, in_col in metric_cols.items():
                vals = positive_log10(frame[in_col]) if out_col.startswith("log_") and in_col in frame else np.array([])
                if not out_col.startswith("log_") and in_col in frame:
                    raw = pd.to_numeric(frame[in_col], errors="coerce")
                    vals = raw[np.isfinite(raw)].to_numpy(dtype=float)
                row[f"{out_col}_median"] = float(np.median(vals)) if len(vals) else math.nan
                row[f"{out_col}_p90"] = float(np.quantile(vals, 0.9)) if len(vals) else math.nan
            metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows).sort_values(["tau", "frame"])

    summary.to_csv(output_root / "fixed_tau_exact_summary.csv", index=False)
    metrics.to_csv(output_root / "fixed_tau_exact_local_metric_summary.csv", index=False)
    summary.to_json(output_root / "fixed_tau_exact_summary.json", orient="records", indent=2)
    metrics.to_json(output_root / "fixed_tau_exact_local_metric_summary.json", orient="records", indent=2)

    eligible = summary[(summary["success_1e12"] == summary["total_cases"]) & (summary["local_accepted"] >= 15)].copy()
    if len(eligible):
        best_key = str(eligible.sort_values(["median_success_time_sec", "tau"]).iloc[0]["tau_key"])
    else:
        best_key = str(summary.sort_values(["success_1e12", "local_accepted", "median_success_time_sec"], ascending=[False, False, True]).iloc[0]["tau_key"])
    return summary, metrics, best_key


def plot_all(output_root: Path, summary: pd.DataFrame, metrics: pd.DataFrame, trial: pd.DataFrame, trace: pd.DataFrame, best_key: str) -> None:
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    tau_labels = summary["label"].tolist()
    x = np.arange(len(summary))
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.1), constrained_layout=True)
    axes[0, 0].plot(x, summary["success_1e12"], marker="o")
    axes[0, 0].set_title("Success")
    axes[0, 0].set_ylabel("success / 18")
    axes[0, 1].plot(x, summary["median_success_time_sec"], marker="o")
    axes[0, 1].set_title("Time")
    axes[0, 1].set_ylabel("median success time (s)")
    axes[1, 0].plot(x, summary["local_accepted"], marker="o")
    axes[1, 0].set_title(r"Local accepted, $r_k<10^{-4}$")
    axes[1, 0].set_ylabel("accepted SSN trials")
    axes[1, 1].plot(x, np.log10(np.maximum(summary["median_best_residual"].astype(float), np.finfo(float).tiny)), marker="o")
    axes[1, 1].axhline(-12, color="0.3", lw=0.8, ls=":")
    axes[1, 1].set_title("Final accuracy")
    axes[1, 1].set_ylabel(r"$\log_{10}$ median best residual")
    for ax in axes.ravel():
        ax.set_xticks(x, tau_labels, rotation=35, ha="right")
        ax.grid(alpha=0.22)
        ax.set_xlabel(r"$\tau$ in $\mu_k=\tau r_k$")
    fig.savefig(fig_dir / "fixed_tau_exact_leaderboard.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "fixed_tau_exact_leaderboard.pdf", bbox_inches="tight")
    plt.close(fig)

    accepted = metrics[metrics["frame"].eq("local_accepted")].copy()
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.0), constrained_layout=True)
    panels = [
        ("log_direction_over_r_median", r"median $\log_{10}(\|d_k\|/r_k)$"),
        ("log_reg_linear_resid_over_r2_median", r"median $\log_{10}(\|(J+\mu I)d-R\|/r_k^2)$"),
        ("log_unreg_linear_resid_over_r2_median", r"median $\log_{10}(\|Jd-R\|/r_k^2)$"),
    ]
    for ax, (col, ylabel) in zip(axes, panels):
        ax.plot(np.arange(len(accepted)), accepted[col], marker="o")
        ax.set_xticks(np.arange(len(accepted)), accepted["label"], rotation=35, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_xlabel(r"$\tau$")
        ax.grid(alpha=0.22)
    fig.suptitle("Experiment B: exact local regularized inverse diagnostics, accepted SSN trials")
    fig.savefig(fig_dir / "experiment_B_exact_inverse_bound_vs_tau.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "experiment_B_exact_inverse_bound_vs_tau.pdf", bbox_inches="tight")
    plt.close(fig)

    best = trial[
        trial["tau_key"].eq(best_key)
        & (pd.to_numeric(trial["r_k"], errors="coerce") < 1e-4)
        & trial["accepted"].astype(bool)
    ].copy()
    best["log_r"] = np.log10(pd.to_numeric(best["r_k"], errors="coerce").clip(lower=np.finfo(float).tiny))
    for col in ["direction_over_r", "unregularized_linear_residual_over_r2", "restored_trial_quadratic_ratio"]:
        best[f"log_{col}"] = np.log10(pd.to_numeric(best[col], errors="coerce").clip(lower=np.finfo(float).tiny))
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.0), constrained_layout=True)
    colors = {"small": "#0072B2", "medium": "#009E73", "large": "#D55E00"}
    markers = {"dense_exp": "o", "dense_four_block": "s"}
    for (size, spectrum), group in best.groupby(["size_label", "dense_spectrum"]):
        style = {"s": 18, "alpha": 0.62, "c": colors.get(size, "0.4"), "marker": markers.get(spectrum, "o"), "edgecolors": "none"}
        axes[0].scatter(group["log_r"], group["log_direction_over_r"], **style)
        axes[1].scatter(group["log_r"], group["log_unregularized_linear_residual_over_r2"], **style)
        axes[2].scatter(group["log_r"], group["log_restored_trial_quadratic_ratio"], **style)
    axes[0].set_ylabel(r"$\log_{10}(\|d_k\|/r_k)$")
    axes[1].set_ylabel(r"$\log_{10}(\|Jd-R\|/r_k^2)$")
    axes[2].set_ylabel(r"$\log_{10}(\|\mathcal{R}(z_k^R)\|/r_k^2)$")
    for ax in axes:
        ax.set_xlabel(r"$\log_{10} r_k$")
        ax.grid(alpha=0.22)
    title_label = str(summary.loc[summary["tau_key"].eq(best_key), "label"].iloc[0])
    fig.suptitle(f"Experiment B detail: {title_label}, accepted SSN, $r_k<10^{{-4}}$ (n={len(best)})")
    fig.savefig(fig_dir / "experiment_B_exact_best_tau_local_scatter.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "experiment_B_exact_best_tau_local_scatter.pdf", bbox_inches="tight")
    plt.close(fig)

    local = trial[pd.to_numeric(trial["r_k"], errors="coerce") < 1e-4].copy()
    for col in ["compat_ratio", "restored_trial_quadratic_ratio"]:
        local[f"log_{col}"] = np.log10(pd.to_numeric(local[col], errors="coerce").clip(lower=np.finfo(float).tiny))
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), constrained_layout=True)
    for ax, data, title in [
        (axes[0], local, "All fixed tau trials, local"),
        (axes[1], local[local["tau_key"].eq(best_key)], f"{title_label}, local"),
    ]:
        rejected = data[~data["accepted"].astype(bool)]
        accepted_data = data[data["accepted"].astype(bool)]
        ax.scatter(rejected["log_compat_ratio"], rejected["log_restored_trial_quadratic_ratio"], s=11, c="0.75", alpha=0.25, edgecolors="none", label="rejected")
        ax.scatter(accepted_data["log_compat_ratio"], accepted_data["log_restored_trial_quadratic_ratio"], s=18, c="#0072B2", alpha=0.62, edgecolors="none", label="accepted")
        if len(data):
            lo = float(np.nanpercentile(np.r_[data["log_compat_ratio"], data["log_restored_trial_quadratic_ratio"]], 1))
            hi = float(np.nanpercentile(np.r_[data["log_compat_ratio"], data["log_restored_trial_quadratic_ratio"]], 99))
            ax.plot([lo, hi], [lo, hi], color="0.25", lw=0.9, ls="--")
        ax.set_title(title)
        ax.set_xlabel(r"$\log_{10}(\|\delta_{\pi,k}\|/r_k^2)$")
        ax.set_ylabel(r"$\log_{10}(\|\mathcal{R}(z_k^R)\|/r_k^2)$")
        ax.grid(alpha=0.22)
        ax.legend(frameon=False)
    fig.suptitle("Experiment C: compatibility calibration")
    fig.savefig(fig_dir / "experiment_C_exact_compat_calibration.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "experiment_C_exact_compat_calibration.pdf", bbox_inches="tight")
    plt.close(fig)

    selected_keys = {tau_key(tau) for tau in SELECTED_TAUS}
    trace_sel = trace[trace["tau_key"].isin(selected_keys)].copy()
    if len(trace_sel):
        trace_sel["residual_norm"] = pd.to_numeric(trace_sel["residual_norm"], errors="coerce").clip(lower=np.finfo(float).tiny)
        trace_sel["cum_time_sec"] = pd.to_numeric(trace_sel["cum_time_sec"], errors="coerce")
        fig, axes = plt.subplots(3, 6, figsize=(15.0, 7.2), sharey=True, constrained_layout=True)
        problems = sorted(trace_sel["problem_id"].dropna().unique())
        colors_tau = plt.cm.tab10(np.linspace(0, 1, len(selected_keys)))
        key_color = {key: colors_tau[i] for i, key in enumerate(sorted(selected_keys))}
        for ax, problem_id in zip(axes.ravel(), problems):
            sub = trace_sel[trace_sel["problem_id"].eq(problem_id)]
            for key, group in sub.groupby("tau_key"):
                group = group.sort_values("cum_time_sec")
                label = str(group["tau_label"].iloc[0])
                ax.plot(group["cum_time_sec"], group["residual_norm"], color=key_color.get(key), lw=1.0, alpha=0.8, label=label)
            short = problem_id.replace("dense_", "").replace("dense_", "").replace("_seed", " ")
            short = short.replace("small_", "S ").replace("medium_", "M ").replace("large_", "L ")
            short = short.replace("dense_exp", "exp").replace("dense_four_block", "four")
            ax.set_title(short, fontsize=8)
            ax.set_yscale("log")
            ax.axhline(1e-12, color="0.25", lw=0.7, ls=":")
            ax.grid(alpha=0.16)
        handles, labels = axes.ravel()[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=8, frameon=False)
        fig.supxlabel("elapsed time (s)")
        fig.supylabel("residual norm")
        fig.savefig(fig_dir / "fixed_tau_exact_residual_vs_time_selected.png", dpi=300, bbox_inches="tight")
        fig.savefig(fig_dir / "fixed_tau_exact_residual_vs_time_selected.pdf", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=Path("outputs/fixed_tau_exact_diagnostics_20260629"))
    parser.add_argument("--workers", type=int, default=72)
    parser.add_argument("--reg", type=float, default=1e-4)
    parser.add_argument("--large-n", type=int, default=3000)
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs(args.reg, args.large_n)
    (args.output_root / "manifest.json").write_text(
        json.dumps({"jobs": [asdict(job) for job in jobs], "taus": TAUS, "reg": args.reg, "large_n": args.large_n}, indent=2),
        encoding="utf-8",
    )

    results: list[dict[str, Any]] = []
    if args.workers <= 1:
        for job in jobs:
            result = run_one(asdict(job), str(args.output_root))
            results.append(result)
            print(f"done {tau_label(job.tau)} {job.size_label} {job.spectrum} seed={job.seed}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            future_map = {pool.submit(run_one, asdict(job), str(args.output_root)): job for job in jobs}
            for future in as_completed(future_map):
                job = future_map[future]
                result = future.result()
                results.append(result)
                print(f"done {tau_label(job.tau)} {job.size_label} {job.spectrum} seed={job.seed}", flush=True)

    result_frame, trace_frame, trial_frame = read_outputs(args.output_root, results)
    summary, metrics, best_key = summarize(result_frame, trial_frame, args.output_root)
    plot_all(args.output_root, summary, metrics, trial_frame, trace_frame, best_key)
    print("BEST_KEY", best_key, flush=True)
    print(summary.to_string(index=False), flush=True)
    accepted = metrics[metrics["frame"].eq("local_accepted")]
    print(accepted.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
