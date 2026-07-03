"""Run Hybrid SSN-PPA fallback experiments.

This driver is intentionally separate from the main experiment bundle.  It
compares the existing Hybrid-SSN-EG baseline against two PPA fallback variants:
``hybrid_ppa_one_shot`` and ``hybrid_ppa_inner``.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from full_exp_line.algorithms import AlgorithmParams, run_method
from full_exp_line.losses import SquaredLoss, make_squared_loss
from full_exp_line.projection import normalize_spectrum
from full_exp_line.spectral import SpectralProblem, make_spectrum

METHOD_LABELS = {
    "hybrid_full": "Hybrid-SSN-EG",
    "hybrid_ppa_one_shot": "Hybrid-SSN-PPA-OneShot",
    "hybrid_ppa_inner": "Hybrid-SSN-PPA-Inner",
    "hybrid_ppa_block_inner": "Hybrid-SSN-PPA-BlockInner",
}

DEFAULT_METHODS = ("hybrid_full", "hybrid_ppa_one_shot", "hybrid_ppa_inner")
ALL_METHODS = DEFAULT_METHODS + ("hybrid_ppa_block_inner",)
DEFAULT_PROBLEMS = (
    "dense_ridge_quadratic",
    "topk_quadratic",
    "cvar_quadratic",
    "tie_boundary_quadratic",
    "rank_deficient_quadratic",
)

EVENT_LEVELS = {
    "SSN_FULL": 2.0,
    "LS_FIRST": 2.0,
    "LS_BACKTRACK": 1.8,
    "PPA_FALLBACK": 1.0,
    "EG_FALLBACK": 0.0,
    "STAGNATION_EG_OVERRIDE": 0.0,
    "PRECISION_SWITCH": 0.5,
    "FAIL": -0.5,
}


def _split_csv(value: str, cast=str) -> list:
    if value is None or value == "":
        return []
    return [cast(part.strip()) for part in value.split(",") if part.strip()]


def _split_optional_float_csv(value: str) -> list[float | None]:
    if value is None or value.strip() == "":
        return [None]
    out: list[float | None] = []
    for part in value.split(","):
        token = part.strip().lower()
        if not token:
            continue
        out.append(None if token in {"none", "null", "scalar"} else float(token))
    return out or [None]


def _standardize_columns(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float).copy()
    A -= A.mean(axis=0, keepdims=True)
    scale = A.std(axis=0, keepdims=True)
    scale[scale < 1e-12] = 1.0
    return A / scale


def dense_weights(n: int) -> np.ndarray:
    return normalize_spectrum(np.linspace(2.0, 1.0, int(n), dtype=float))


def build_problem(problem_type: str, n: int, d: int, seed: int) -> SpectralProblem:
    key = problem_type.lower()
    metadata = {
        "stage": "ppa",
        "loss_type": "squared",
        "problem_type": key,
        "n": n,
        "d": d,
    }
    if key == "dense_ridge_quadratic":
        loss, _ = make_squared_loss(n, d, seed, kappa=10.0, tau_tie=1e-3, reg=1e-2)
        sigma = dense_weights(n)
        metadata.update({"spectrum": "dense_linear", "kappa": 10.0, "tau_tie": 1e-3, "reg": 1e-2})
    elif key == "topk_quadratic":
        loss, _ = make_squared_loss(n, d, seed, kappa=30.0, tau_tie=1e-5, reg=1e-4)
        sigma = make_spectrum("topk", n, 0.10)
        metadata.update({"spectrum": "topk:0.10", "kappa": 30.0, "tau_tie": 1e-5, "reg": 1e-4})
    elif key == "cvar_quadratic":
        loss, _ = make_squared_loss(n, d, seed, kappa=30.0, tau_tie=1e-5, reg=1e-4)
        sigma = make_spectrum("cvar", n, 0.90)
        metadata.update({"spectrum": "cvar:0.90", "kappa": 30.0, "tau_tie": 1e-5, "reg": 1e-4})
    elif key == "tie_boundary_quadratic":
        loss, _ = make_squared_loss(n, d, seed, kappa=100.0, outlier_frac=0.05, tau_tie=1e-10, reg=1e-5)
        sigma = make_spectrum("topk", n, 0.05)
        metadata.update({"spectrum": "topk:0.05", "kappa": 100.0, "tau_tie": 1e-10, "reg": 1e-5, "outlier_or_flip": 0.05})
    elif key == "rank_deficient_quadratic":
        rng = np.random.default_rng(seed)
        rank = max(1, min(d - 1, d // 4)) if d > 1 else 1
        U = rng.normal(size=(n, rank))
        V = rng.normal(size=(d, rank))
        A = _standardize_columns(U @ V.T / math.sqrt(float(rank)))
        w_true = rng.normal(size=d)
        b = A @ w_true + 0.05 * rng.normal(size=n)
        loss = SquaredLoss(A=A, b=b, reg=1e-6)
        sigma = make_spectrum("topk", n, 0.10)
        metadata.update({"spectrum": "topk:0.10", "kappa": "rank_deficient", "tau_tie": 0.0, "reg": 1e-6, "rank": rank})
    else:
        raise ValueError(f"unknown problem type: {problem_type}")
    return SpectralProblem(f"ppa_{key}_n{n}_d{d}_seed{seed}", loss, sigma, seed, metadata)


def enrich_trace(rows: list[dict[str, object]], *, run_id: str, label: str, problem_type: str, beta: float, kappa1: float, c_ppa: float, mu_lambda: float | None, target_rel: float | None, target_quad: float | None, target_summable_eps0: float | None, envelope_window: int, envelope_xi0: float, envelope_eps0: float) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.sort_values("k", kind="stable").reset_index(drop=True)
    frame["run_id"] = run_id
    frame["method_label"] = label
    frame["algorithm"] = label
    frame["problem_type"] = problem_type
    frame["beta"] = beta
    frame["kappa1"] = kappa1
    frame["c_ppa"] = c_ppa
    frame["mu_lambda_setting"] = np.nan if mu_lambda is None else float(mu_lambda)
    frame["ppa_target_rel_setting"] = np.nan if target_rel is None else float(target_rel)
    frame["ppa_target_quad_setting"] = np.nan if target_quad is None else float(target_quad)
    frame["ppa_target_summable_eps0_setting"] = np.nan if target_summable_eps0 is None else float(target_summable_eps0)
    frame["ppa_envelope_window_setting"] = int(envelope_window)
    frame["ppa_envelope_xi0_setting"] = float(envelope_xi0)
    frame["ppa_envelope_eps0_setting"] = float(envelope_eps0)
    frame["step_type"] = frame["event_type"]
    residual = pd.to_numeric(frame["residual_norm"], errors="coerce")
    prev = residual.shift(1)
    frame["r"] = prev
    frame["r_next"] = residual
    tiny = np.finfo(float).tiny
    frame["log10_r"] = np.log10(np.maximum(prev.to_numpy(dtype=float), tiny))
    frame["log10_r_next"] = np.log10(np.maximum(residual.to_numpy(dtype=float), tiny))
    frame["ratio_linear"] = residual / np.maximum(prev, tiny)
    frame["ratio_quadratic"] = residual / np.maximum(prev * prev, tiny)
    frame.loc[frame["event_type"].isin(["INIT", "STOP"]), ["r", "log10_r", "ratio_linear", "ratio_quadratic"]] = np.nan
    return frame


def _finite_numeric(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric[np.isfinite(numeric)]


def _median_last(values: pd.Series, n: int = 20) -> float:
    numeric = _finite_numeric(values)
    if numeric.empty:
        return math.nan
    return float(numeric.tail(n).median())


def _mean_finite(values: pd.Series) -> float:
    numeric = _finite_numeric(values)
    if numeric.empty:
        return math.nan
    return float(numeric.mean())


def summarize(traces: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    thresholds = [1e-6, 1e-8, 1e-10]
    for run_id, group in traces.groupby("run_id", sort=False):
        active = group[~group["event_type"].isin(["INIT", "STOP"])].copy()
        ordered = group.sort_values("k", kind="stable")
        initial = float(pd.to_numeric(ordered["residual_norm"], errors="coerce").dropna().iloc[0])
        final = float(pd.to_numeric(ordered["residual_norm"], errors="coerce").dropna().iloc[-1])
        wall_time = float(pd.to_numeric(ordered["cum_time_sec"], errors="coerce").max())
        row = {
            "run_id": run_id,
            "algorithm": str(group["algorithm"].iloc[0]),
            "method": str(group["method"].iloc[0]),
            "problem": str(group["problem_type"].iloc[0]),
            "problem_id": str(group["problem_id"].iloc[0]),
            "seed": int(group["seed"].iloc[0]),
            "beta": float(group["beta"].iloc[0]),
            "kappa1": float(group["kappa1"].iloc[0]),
            "c_ppa": float(group["c_ppa"].iloc[0]),
            "mu_lambda_setting": float(group["mu_lambda_setting"].iloc[0]) if np.isfinite(float(group["mu_lambda_setting"].iloc[0])) else math.nan,
            "ppa_target_rel_setting": float(group["ppa_target_rel_setting"].iloc[0]) if np.isfinite(float(group["ppa_target_rel_setting"].iloc[0])) else math.nan,
            "ppa_target_quad_setting": float(group["ppa_target_quad_setting"].iloc[0]) if np.isfinite(float(group["ppa_target_quad_setting"].iloc[0])) else math.nan,
            "success": bool(final <= 1e-8 or final <= initial / 1e8),
            "initial_residual": initial,
            "final_residual": final,
            "residual_reduction": initial / max(final, np.finfo(float).tiny),
            "final_r1_norm": float(pd.to_numeric(ordered["residual_block1_norm"], errors="coerce").dropna().iloc[-1]) if "residual_block1_norm" in ordered else math.nan,
            "final_r2_norm": float(pd.to_numeric(ordered["residual_block2_norm"], errors="coerce").dropna().iloc[-1]) if "residual_block2_norm" in ordered else math.nan,
            "outer_iters": int(len(active)),
            "ssn_accept_count": int(active["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK"]).sum()),
            "fallback_count": int(active["event_type"].isin(["EG_FALLBACK", "PPA_FALLBACK", "STAGNATION_EG_OVERRIDE"]).sum()),
            "eg_count": int(active["event_type"].isin(["EG_FALLBACK", "STAGNATION_EG_OVERRIDE"]).sum()),
            "ppa_count": int((active["event_type"] == "PPA_FALLBACK").sum()),
            "ppa_certificate_pass_rate": float(pd.to_numeric(active.loc[active["event_type"] == "PPA_FALLBACK", "accepted_ppa_tolerance"], errors="coerce").mean()) if int((active["event_type"] == "PPA_FALLBACK").sum()) else math.nan,
            "avg_ppa_inner_iters": _mean_finite(active.loc[active["event_type"] == "PPA_FALLBACK", "ppa_inner_iters"]),
            "avg_ppa_cg_iters": _mean_finite(active.loc[active["event_type"] == "PPA_FALLBACK", "ppa_cg_iters_total"]),
            "median_linear_ratio_late": _median_last(active["ratio_linear"]),
            "median_quadratic_ratio_late_ssn": _median_last(active.loc[active["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK"]), "ratio_quadratic"]),
            "wall_time": wall_time,
        }
        for threshold in thresholds:
            reached = ordered[pd.to_numeric(ordered["residual_norm"], errors="coerce") <= threshold]
            suffix = f"1e{int(math.log10(threshold))}"
            row[f"iters_to_{suffix}"] = math.nan if reached.empty else int(reached["k"].iloc[0])
            row[f"time_to_{suffix}"] = math.nan if reached.empty else float(reached["cum_time_sec"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def _first_panel_subset(traces: pd.DataFrame) -> pd.DataFrame:
    if traces.empty:
        return traces
    beta = sorted(traces["beta"].dropna().unique())[-1]
    kappa1 = sorted(traces["kappa1"].dropna().unique())[0]
    c_ppa = sorted(traces["c_ppa"].dropna().unique())[0]
    seed = sorted(traces["seed"].dropna().unique())[0]
    baseline = traces["method"] == "hybrid_full"
    selected = (traces["beta"] == beta) & (traces["kappa1"] == kappa1) & (traces["c_ppa"] == c_ppa) & (traces["seed"] == seed)
    return traces[(baseline | selected) & (traces["seed"] == seed)].copy()


def make_plots(output_root: Path, traces: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = output_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    panel = _first_panel_subset(traces)
    if panel.empty:
        return
    problems = list(dict.fromkeys(panel["problem_type"].tolist()))
    colors = {
        "Hybrid-SSN-EG": "#4c78a8",
        "Hybrid-SSN-PPA-OneShot": "#f58518",
        "Hybrid-SSN-PPA-Inner": "#54a24b",
    }

    fig, axes = plt.subplots(len(problems), 1, figsize=(8.0, max(3.0, 2.4 * len(problems))), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, problem in zip(axes, problems):
        sub = panel[(panel["problem_type"] == problem) & (~panel["event_type"].isin(["STOP"]))]
        for label, g in sub.groupby("algorithm", sort=False):
            gg = g.sort_values("k")
            ax.plot(gg["k"], np.log10(np.maximum(pd.to_numeric(gg["residual_norm"], errors="coerce"), np.finfo(float).tiny)), label=label, color=colors.get(label), linewidth=1.8)
        ax.set_title(problem)
        ax.set_ylabel("log10 residual")
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("outer iteration")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(3, len(handles)), frameon=False)
        fig.subplots_adjust(top=0.90)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(figures / "ppa_residual_trajectories.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(len(problems), 1, figsize=(8.0, max(3.0, 2.1 * len(problems))), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, problem in zip(axes, problems):
        sub = panel[(panel["problem_type"] == problem) & (~panel["event_type"].isin(["INIT", "STOP"]))]
        for offset, (label, g) in enumerate(sub.groupby("algorithm", sort=False)):
            y = g["event_type"].map(EVENT_LEVELS).fillna(-0.25).astype(float) + 0.06 * offset
            ax.scatter(g["k"], y, s=13, label=label, color=colors.get(label), alpha=0.80)
        ax.set_title(problem)
        ax.set_yticks([-0.5, 0.0, 1.0, 2.0])
        ax.set_yticklabels(["fail", "EG", "PPA", "SSN"])
        ax.grid(True, axis="x", alpha=0.25)
    axes[-1].set_xlabel("outer iteration")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(3, len(handles)), frameon=False)
        fig.subplots_adjust(top=0.90)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(figures / "ppa_step_timeline.png", dpi=220)
    plt.close(fig)

    ppa = panel[panel["event_type"] == "PPA_FALLBACK"].copy()
    if not ppa.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        for label, g in ppa.groupby("algorithm", sort=False):
            ax.scatter(g["k"], pd.to_numeric(g["ppa_residual_scaled"], errors="coerce"), s=18, label=label, color=colors.get(label), alpha=0.85)
        for c_ppa, g in ppa.groupby("c_ppa"):
            ax.axhline(float(c_ppa), linestyle="--", linewidth=1.0, color="#666666", alpha=0.45)
        ax.set_yscale("log")
        ax.set_xlabel("outer iteration")
        ax.set_ylabel("mu^2 ||G_k(w_{k+1})||")
        ax.set_title("PPA residual certificate")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figures / "ppa_residual_certificate.png", dpi=220)
        plt.close(fig)

    ssn = panel[panel["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK"])].copy()
    ssn["quad_log"] = np.log10(np.maximum(pd.to_numeric(ssn["ratio_quadratic"], errors="coerce"), np.finfo(float).tiny))
    ssn = ssn[np.isfinite(ssn["quad_log"])]
    if not ssn.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        for label, g in ssn.groupby("algorithm", sort=False):
            ax.scatter(g["log10_r"], g["quad_log"], s=18, label=label, color=colors.get(label), alpha=0.80)
        ax.set_xlabel("log10 r_k")
        ax.set_ylabel("log10(r_{k+1} / r_k^2)")
        ax.set_title("SSN accepted-step quadratic ratio")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figures / "ppa_quadratic_ratio_ssn.png", dpi=220)
        plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs") / "ppa_experiments")
    parser.add_argument("--quick", action="store_true", help="Use a small smoke grid.")
    parser.add_argument("--problems", default=",".join(DEFAULT_PROBLEMS))
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--betas", default="0.35,0.40,0.45,0.50")
    parser.add_argument("--kappa1s", default="0.1,1.0,10.0")
    parser.add_argument("--c-ppas", default="0.1,1.0,10.0")
    parser.add_argument("--ppa-mu-lambdas", default="", help="Comma-separated block metric mu_lambda values; empty means scalar PPA.")
    parser.add_argument("--ppa-target-rel", type=float, default=None)
    parser.add_argument("--ppa-target-quad", type=float, default=None)
    parser.add_argument("--ppa-target-summable-eps0", type=float, default=None)
    parser.add_argument("--ppa-target-summable-delta", type=float, default=0.1)
    parser.add_argument("--ppa-envelope-window", type=int, default=0)
    parser.add_argument("--ppa-envelope-xi0", type=float, default=0.0)
    parser.add_argument("--ppa-envelope-delta", type=float, default=0.1)
    parser.add_argument("--ppa-envelope-eps0", type=float, default=0.0)
    parser.add_argument("--ppa-use-fallback-count", action="store_true")
    parser.add_argument("--ppa-reject-failed-certificate", dest="ppa_reject_failed_certificate", action="store_true", default=True)
    parser.add_argument("--ppa-allow-failed-certificate", dest="ppa_reject_failed_certificate", action="store_false")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--d", type=int, default=20)
    parser.add_argument("--max-outer", type=int, default=200)
    parser.add_argument("--max-inner", type=int, default=1000)
    parser.add_argument("--time-limit", type=float, default=60.0)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--rho-e", type=float, default=0.5)
    parser.add_argument("--rho-n", type=float, default=0.9)
    parser.add_argument("--c-pi", type=float, default=10.0)
    parser.add_argument("--ppa-max-inner-iters", type=int, default=20)
    parser.add_argument("--ppa-cg-rtol", type=float, default=1e-9)
    parser.add_argument("--ppa-cg-atol", type=float, default=1e-12)
    parser.add_argument("--skip-plots", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.quick:
        args.seeds = "0"
        args.betas = "0.50"
        args.kappa1s = "1.0"
        args.c_ppas = "1.0"
        args.n = min(args.n, 30)
        args.d = min(args.d, 10)
        args.max_outer = min(args.max_outer, 20)
        args.time_limit = min(args.time_limit, 15.0)

    output_root = args.output_root.resolve()
    (output_root / "results" / "raw").mkdir(parents=True, exist_ok=True)
    (output_root / "results" / "summary").mkdir(parents=True, exist_ok=True)
    problems = _split_csv(args.problems, str)
    methods = _split_csv(args.methods, str)
    seeds = _split_csv(args.seeds, int)
    betas = _split_csv(args.betas, float)
    kappa1s = _split_csv(args.kappa1s, float)
    c_ppas = _split_csv(args.c_ppas, float)
    mu_lambdas = _split_optional_float_csv(args.ppa_mu_lambdas)

    unknown_methods = sorted(set(methods) - set(ALL_METHODS))
    if unknown_methods:
        raise ValueError(f"unknown methods for this driver: {unknown_methods}")

    base_params = AlgorithmParams(
        max_outer=args.max_outer,
        max_inner=args.max_inner,
        time_limit=args.time_limit,
        tol=args.tol,
        rho_E=args.rho_e,
        rho_N=args.rho_n,
        c_pi=args.c_pi,
        forcing_abs_floor=1e-12,
        ppa_target_rel=args.ppa_target_rel,
        ppa_target_quad=args.ppa_target_quad,
        ppa_target_summable_eps0=args.ppa_target_summable_eps0,
        ppa_target_summable_delta=args.ppa_target_summable_delta,
        ppa_envelope_window=args.ppa_envelope_window,
        ppa_envelope_xi0=args.ppa_envelope_xi0,
        ppa_envelope_delta=args.ppa_envelope_delta,
        ppa_envelope_eps0=args.ppa_envelope_eps0,
        ppa_mu_use_fallback_count=args.ppa_use_fallback_count,
        ppa_reject_failed_certificate=args.ppa_reject_failed_certificate,
        ppa_max_inner_iters=args.ppa_max_inner_iters,
        ppa_cg_rtol=args.ppa_cg_rtol,
        ppa_cg_atol=args.ppa_cg_atol,
    )
    config = {
        "methods": methods,
        "problems": problems,
        "seeds": seeds,
        "betas": betas,
        "kappa1s": kappa1s,
        "c_ppas": c_ppas,
        "mu_lambdas": mu_lambdas,
        "n": args.n,
        "d": args.d,
        "params": base_params.__dict__,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    (output_root / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    all_frames: list[pd.DataFrame] = []
    start = perf_counter()
    baseline_done: set[tuple[str, int]] = set()
    for problem_type in problems:
        for seed in seeds:
            problem = build_problem(problem_type, args.n, args.d, seed)
            for beta in betas:
                for kappa1 in kappa1s:
                    for c_ppa in c_ppas:
                        for method in methods:
                            method_mu_lambdas = mu_lambdas if method == "hybrid_ppa_block_inner" else [None]
                            for mu_lambda in method_mu_lambdas:
                                if method == "hybrid_full":
                                    key = (problem_type, seed)
                                    if key in baseline_done:
                                        continue
                                    baseline_done.add(key)
                                params = replace(base_params, ppa_beta=beta, ppa_kappa1=kappa1, ppa_c=c_ppa, ppa_mu_lambda=mu_lambda)
                                mu_tag = "scalar" if mu_lambda is None else f"mulam{mu_lambda:g}"
                                run_id = f"{method}__{problem_type}__seed{seed}__beta{beta:g}__kappa{kappa1:g}__cppa{c_ppa:g}__{mu_tag}"
                                rows = run_method(problem, method, params, output_root)
                                frame = enrich_trace(rows, run_id=run_id, label=METHOD_LABELS[method], problem_type=problem_type, beta=beta, kappa1=kappa1, c_ppa=c_ppa, mu_lambda=mu_lambda, target_rel=args.ppa_target_rel, target_quad=args.ppa_target_quad, target_summable_eps0=args.ppa_target_summable_eps0, envelope_window=args.ppa_envelope_window, envelope_xi0=args.ppa_envelope_xi0, envelope_eps0=args.ppa_envelope_eps0)
                                raw_dir = output_root / "results" / "raw" / problem_type
                                raw_dir.mkdir(parents=True, exist_ok=True)
                                frame.to_csv(raw_dir / f"{run_id}.csv", index=False)
                                all_frames.append(frame)
                                final = float(pd.to_numeric(frame["residual_norm"], errors="coerce").dropna().iloc[-1])
                                print(f"{run_id}: final residual {final:.3e}")

    traces = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
    traces.to_csv(output_root / "results" / "raw" / "ppa_traces.csv", index=False)
    summary = summarize(traces) if not traces.empty else pd.DataFrame()
    summary.to_csv(output_root / "results" / "summary" / "ppa_summary.csv", index=False)
    if not args.skip_plots and not traces.empty:
        make_plots(output_root, traces)

    manifest = {
        "elapsed_seconds": perf_counter() - start,
        "trace_rows": int(len(traces)),
        "runs": int(summary.shape[0]) if not summary.empty else 0,
        "successes": int(summary["success"].sum()) if not summary.empty else 0,
        "output_root": str(output_root),
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
