"""Benchmark CAPR on the README synthetic cases and notebook real-data cases."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
import warnings

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PACKAGE_PARENT = ROOT.parent
ADMM_ROOT = ROOT / "ADMM-for-rank-based-loss-master"
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from full_exp_line.algorithms import AlgorithmParams, run_method
from full_exp_line.experiments import build_problem as build_exp_problem
from full_exp_line.experiments import default_specs
from full_exp_line.losses import LogisticLoss
from full_exp_line.run_ppa_experiments import build_problem as build_ppa_problem
from full_exp_line.spectral import SpectralProblem


PPA_CASES = (
    "dense_ridge_quadratic",
    "topk_quadratic",
    "cvar_quadratic",
    "rank_deficient_quadratic",
)

EXP_CASES = (
    "s0_squared_well_top10",
    "s0_logistic_flip_cvar95",
    "s1_logistic_cvar99",
    "s1_squared_piecewise",
    "s1_scale_n100_d10",
    "s1_scale_n200_d10",
    "s1_scale_n500_d20",
    "s1_scale_n1000_d20",
)

REAL_CASES = (
    "notebook_synthetic_superquantile_q0p5_bce_l2_0",
    "notebook_ad_superquantile_q0p5_bce_l2_0",
    "notebook_svmguide1_superquantile_q0p5_bce_l2_0",
)

ALGORITHMS = (
    {"key": "ssn_eg", "method": "hybrid_full", "label": "SSN+EG"},
    {"key": "ssn_ppa_inner", "method": "hybrid_ppa_inner", "label": "SSN+PPA"},
    {"key": "capr_direct_fixed", "method": "hybrid_capr_direct", "label": "CAPR direct"},
    {"key": "capr_warm_fixed", "method": "hybrid_capr_warmstart", "label": "CAPR warm fixed"},
    {"key": "capr_warm_clip100", "method": "hybrid_capr_warmstart", "label": "CAPR warm clip100"},
    {"key": "capr_warm_switch1e6", "method": "hybrid_capr_warmstart", "label": "CAPR warm switch"},
)

COLORS = {
    "SSN+EG": "#4c78a8",
    "SSN+PPA": "#f58518",
    "CAPR direct": "#e45756",
    "CAPR warm fixed": "#54a24b",
    "CAPR warm clip100": "#72b7b2",
    "CAPR warm switch": "#b279a2",
}


@dataclass(frozen=True)
class RealDataCase:
    case_id: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    weight_function: str
    args: tuple[float, ...]
    l2_reg: float
    origin: str


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in str(value))


def num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def standardize_columns(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float).copy()
    X -= X.mean(axis=0, keepdims=True)
    scale = X.std(axis=0, keepdims=True)
    scale[scale < 1e-12] = 1.0
    return X / scale


def train_test_split_numpy(X: np.ndarray, y: np.ndarray, *, seed: int, test_size: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    perm = rng.permutation(n)
    n_test = int(math.ceil(test_size * n))
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def binarize_labels(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float).reshape(-1)
    unique = np.unique(y)
    if set(unique.tolist()).issubset({-1.0, 1.0}):
        return y.reshape(-1, 1)
    if set(unique.tolist()).issubset({0.0, 1.0}):
        return np.where(y > 0.0, 1.0, -1.0).reshape(-1, 1)
    if unique.size != 2:
        raise ValueError(f"expected binary labels, got {unique}")
    return np.where(y == unique.max(), 1.0, -1.0).reshape(-1, 1)


def load_notebook_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data_path = ADMM_ROOT / "srm_notebook_synthetic_seed17_split.npz"
    if not data_path.exists():
        raise FileNotFoundError(f"missing precomputed notebook split: {data_path}")
    data = np.load(data_path)
    return data["X_train"], data["X_test"], data["y_train"], data["y_test"]


def load_ad_data(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = ADMM_ROOT / "dataset" / "ad.data"
    rows: list[list[str]] = []
    with path.open("r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        for row in reader:
            if row and not any(cell.strip() == "?" for cell in row):
                rows.append(row)
    data = np.asarray(rows, dtype=object)
    data[data == "ad."] = 1
    data[data == "nonad."] = -1
    arr = data.astype(float)
    X = standardize_columns(arr[:, :-1])
    y = arr[:, -1].reshape(-1, 1)
    return train_test_split_numpy(X, y, seed=seed, test_size=0.4)


def load_svmguide1_data(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from libsvmdata import fetch_libsvm

        X, y = fetch_libsvm("svmguide1")
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = standardize_columns(np.asarray(X, dtype=float))
    y_pm = binarize_labels(np.asarray(y, dtype=float))
    return train_test_split_numpy(X, y_pm, seed=seed, test_size=0.4)


def repo_weights_ascending(n: int, weight_function: str, args: tuple[float, ...]) -> np.ndarray:
    if weight_function != "superquantile":
        raise ValueError(f"this runner only uses superquantile cases, got {weight_function}")
    q = float(args[0])
    weights = np.zeros(n, dtype=float)
    idx = math.floor(n * q)
    frac = 1.0 - (n - idx - 1.0) / (n * (1.0 - q))
    if frac > 1e-12:
        weights[idx] = frac
        weights[(idx + 1) :] = 1.0 / (n * (1.0 - q))
    else:
        weights[idx:] = 1.0 / (n - idx)
    return weights


def build_real_cases(seed: int) -> list[RealDataCase]:
    cases: list[RealDataCase] = []
    X_train, X_test, y_train, y_test = load_notebook_split()
    cases.append(RealDataCase("notebook_synthetic_superquantile_q0p5_bce_l2_0", X_train, y_train, X_test, y_test, "superquantile", (0.5,), 0.0, "run_SRM_SSN.ipynb synthetic split"))
    X_train_ad, X_test_ad, y_train_ad, y_test_ad = load_ad_data(seed=seed)
    cases.append(RealDataCase("notebook_ad_superquantile_q0p5_bce_l2_0", X_train_ad, y_train_ad, X_test_ad, y_test_ad, "superquantile", (0.5,), 0.0, "run_SRM_SSN.ipynb dataname=ad setting"))
    X_train_svm, X_test_svm, y_train_svm, y_test_svm = load_svmguide1_data(seed=seed)
    cases.append(RealDataCase("notebook_svmguide1_superquantile_q0p5_bce_l2_0", X_train_svm, y_train_svm, X_test_svm, y_test_svm, "superquantile", (0.5,), 0.0, "run_SRM_SSN.ipynb dataname=svmguide1 setting"))
    return cases


def build_real_problem(case: RealDataCase) -> SpectralProblem:
    sigma_asc = repo_weights_ascending(case.X_train.shape[0], case.weight_function, case.args)
    sigma_desc = sigma_asc[::-1].copy()
    return SpectralProblem(
        problem_id=case.case_id,
        loss=LogisticLoss(A=case.X_train, y=case.y_train.reshape(-1), reg=case.l2_reg),
        sigma=sigma_desc,
        seed=17,
        metadata={
            "stage": "realdata",
            "loss_type": "logistic",
            "spectrum": "superquantile:0.5",
            "origin": case.origin,
            "reg": case.l2_reg,
        },
    )


def build_synthetic_cases(suite: str, ppa_n: int, ppa_d: int, ppa_seed: int) -> list[dict[str, object]]:
    spec_map = {spec.problem_id: spec for spec in default_specs(suite)}
    out: list[dict[str, object]] = []
    for problem_type in PPA_CASES:
        out.append({"case_id": problem_type, "case_source": "ppa_builder", "problem_type": problem_type, "n": ppa_n, "d": ppa_d, "seed": ppa_seed})
    for case_id in EXP_CASES:
        spec = spec_map[case_id]
        out.append({"case_id": case_id, "case_source": "experiments", "problem_type": case_id, "n": spec.n, "d": spec.d, "seed": spec.seed})
    return out


def build_synthetic_problem(case: dict[str, object], suite: str):
    if case["case_source"] == "ppa_builder":
        return build_ppa_problem(str(case["problem_type"]), int(case["n"]), int(case["d"]), int(case["seed"]))
    spec_map = {spec.problem_id: spec for spec in default_specs(suite)}
    return build_exp_problem(spec_map[str(case["problem_type"])])


def base_params(args: argparse.Namespace) -> AlgorithmParams:
    return AlgorithmParams(
        max_outer=args.max_outer,
        max_inner=args.max_inner,
        time_limit=args.time_limit,
        tol=args.tol,
        secondary_tol=args.tol,
        rho_E=args.rho_e,
        rho_N=args.rho_n,
        c_pi=args.c_pi,
        cg_rtol=args.cg_rtol,
        cg_atol=args.cg_atol,
        forcing_abs_floor=args.forcing_abs_floor,
        projector_tol=args.projector_tol,
        max_projector_candidates=args.max_projector_candidates,
        use_ssn0516_mu=True,
        ppa_beta=0.0,
        ppa_kappa1=args.ppa_mu,
        ppa_c=args.ppa_c,
        ppa_target_rel=args.ppa_target_rel,
        ppa_target_summable_eps0=args.ppa_target_summable_eps0,
        ppa_target_summable_delta=args.ppa_target_summable_delta,
        ppa_mu_use_fallback_count=True,
        ppa_reject_failed_certificate=True,
        ppa_max_inner_iters=args.ppa_max_inner_iters,
        ppa_cg_rtol=args.ppa_cg_rtol,
        ppa_cg_atol=args.ppa_cg_atol,
        ppa_retry_max_attempts=args.ppa_retry_max_attempts,
        ppa_retry_gamma_mu=args.ppa_retry_gamma_mu,
        ppa_retry_inner_growth=args.ppa_retry_inner_growth,
        ppa_retry_fixed_target=True,
        ppa_inner_abs_floor=args.eta_floor,
        ppa_retry_robust_phase=args.ppa_retry_robust_phase,
        ppa_robust_maxiter=args.ppa_robust_maxiter,
        capr_sigma_grid=tuple(float(v) for v in str(args.capr_sigma_grid).split(",") if v.strip()),
        capr_max_model_iters=args.capr_max_model_iters,
        capr_max_model_ls=args.capr_max_model_ls,
        capr_warm_start_ppa_inner=True,
        capr_mu_fixed=args.capr_mu,
        capr_mu_base=args.capr_mu,
        capr_mu_floor=args.capr_mu_floor,
        capr_mu_retry_cap=args.capr_mu_retry_cap,
        capr_c_mu=args.capr_c_mu,
        capr_switch_threshold=args.capr_switch_threshold,
        capr_switch_mu_small=args.capr_mu,
        capr_switch_c_mu=args.capr_switch_c_mu,
        capr_max_retry=args.capr_max_retry,
        capr_gamma_mu=args.capr_gamma_mu,
        capr_inner_budget_growth=args.capr_inner_budget_growth,
        capr_eta_profile=args.capr_eta_profile,
        capr_eta_floor=args.eta_floor,
        capr_theta_rel=args.capr_theta_rel,
        capr_theta_mu=args.capr_theta_mu,
        capr_theta_quad=args.capr_theta_quad,
        capr_summable_c0=args.capr_summable_c0,
        capr_summable_delta=args.capr_summable_delta,
    )


def params_for_algorithm(params: AlgorithmParams, algorithm_key: str) -> AlgorithmParams:
    if algorithm_key == "capr_direct_fixed":
        return replace(params, capr_warm_start_ppa_inner=False, capr_mu_profile="fixed")
    if algorithm_key == "capr_warm_fixed":
        return replace(params, capr_warm_start_ppa_inner=True, capr_mu_profile="fixed")
    if algorithm_key == "capr_warm_clip100":
        return replace(params, capr_warm_start_ppa_inner=True, capr_mu_profile="clip", capr_c_mu=100.0)
    if algorithm_key == "capr_warm_switch1e6":
        return replace(params, capr_warm_start_ppa_inner=True, capr_mu_profile="switch", capr_switch_threshold=1e-6)
    return params


def enrich(frame: pd.DataFrame, *, run_id: str, case_id: str, case_source: str, n: int, d: int, seed: int, algorithm: dict[str, str]) -> pd.DataFrame:
    frame = frame.copy()
    frame["run_id"] = run_id
    frame["case_id"] = case_id
    frame["case_source"] = case_source
    frame["case_n"] = int(n)
    frame["case_d"] = int(d)
    frame["case_seed"] = int(seed)
    frame["algorithm_key"] = algorithm["key"]
    frame["algorithm_label"] = algorithm["label"]
    residual = num(frame["residual_norm"])
    prev = residual.shift(1)
    frame["q_ratio"] = residual / np.maximum(prev, np.finfo(float).tiny)
    frame["C_quadratic_ratio"] = residual / np.maximum(prev * prev, np.finfo(float).tiny)
    return frame


def summarize(frame: pd.DataFrame, tol: float) -> dict[str, object]:
    residual = num(frame["residual_norm"]).replace([np.inf, -np.inf], np.nan).dropna()
    times = num(frame["cum_time_sec"]).replace([np.inf, -np.inf], np.nan)
    active = frame[~frame["event_type"].isin(["INIT", "STOP"])] if "event_type" in frame else frame
    events = active["event_type"].value_counts().to_dict() if "event_type" in active else {}
    initial = float(residual.iloc[0]) if not residual.empty else math.nan
    final = float(residual.iloc[-1]) if not residual.empty else math.nan
    best = float(residual.min()) if not residual.empty else math.nan
    reached = frame[num(frame["residual_norm"]) <= tol]
    terms = [str(v) for v in frame.get("termination_reason", pd.Series(dtype=object)).tolist() if str(v) and str(v).lower() != "nan"]
    capr_g_over_eta = num(active.get("capr_actual_G_over_eta", pd.Series(dtype=float))).replace([np.inf, -np.inf], np.nan).dropna()
    return {
        "run_id": str(frame["run_id"].iloc[0]),
        "case_id": str(frame["case_id"].iloc[0]),
        "case_source": str(frame["case_source"].iloc[0]),
        "case_n": int(frame["case_n"].iloc[0]),
        "case_d": int(frame["case_d"].iloc[0]),
        "case_seed": int(frame["case_seed"].iloc[0]),
        "problem_id": str(frame["problem_id"].iloc[0]),
        "algorithm_key": str(frame["algorithm_key"].iloc[0]),
        "algorithm_label": str(frame["algorithm_label"].iloc[0]),
        "method": str(frame["method"].iloc[0]),
        "success": bool(best <= tol) if math.isfinite(best) else False,
        "initial_residual": initial,
        "final_residual": final,
        "best_residual": best,
        "residual_reduction": initial / max(best, np.finfo(float).tiny) if math.isfinite(initial) and math.isfinite(best) else math.nan,
        "time_to_tol": math.nan if reached.empty else float(num(reached["cum_time_sec"]).iloc[0]),
        "trace_time": float(times.max()) if times.notna().any() else math.nan,
        "outer_iterations": int(len(active)),
        "termination_reason": terms[-1] if terms else str(frame.iloc[-1].get("event_type", "")),
        "ssn_steps": int(events.get("SSN_FULL", 0) + events.get("LS_FIRST", 0) + events.get("LS_BACKTRACK", 0)),
        "eg_steps": int(events.get("EG_FALLBACK", 0) + events.get("STAGNATION_EG_OVERRIDE", 0)),
        "ppa_steps": int(events.get("PPA_FALLBACK", 0)),
        "capr_direct_steps": int(events.get("CAPR_DIRECT_ACCEPT", 0)),
        "capr_inner_steps": int(events.get("CAPR_PPA_INNER_ACCEPT", 0)),
        "capr_fail_steps": int(events.get("FAIL", 0)),
        "avg_capr_model_iters": float(num(active.get("capr_model_iters", pd.Series(dtype=float))).replace([np.inf, -np.inf], np.nan).dropna().mean()) if "capr_model_iters" in active else math.nan,
        "avg_ppa_inner_iters": float(num(active.get("ppa_inner_iters", pd.Series(dtype=float))).replace([np.inf, -np.inf], np.nan).dropna().mean()) if "ppa_inner_iters" in active else math.nan,
        "max_capr_G_over_eta": float(capr_g_over_eta.max()) if not capr_g_over_eta.empty else math.nan,
    }


def run_one(task: dict[str, object]) -> dict[str, object]:
    output_root = Path(str(task["output_root"]))
    case = task["case"]
    algorithm = task["algorithm"]
    params = params_for_algorithm(AlgorithmParams(**task["params"]), str(algorithm["key"]))
    if case["family"] == "synthetic":
        problem = build_synthetic_problem(case, str(task["suite"]))
        case_source = str(case["case_source"])
    else:
        problem = build_real_problem(case["real_case"])
        case_source = "notebook_realdata"
    run_id = f"{safe_name(str(case['case_id']))}__{safe_name(str(algorithm['key']))}"
    rows = run_method(problem, str(algorithm["method"]), params, output_root)
    frame = enrich(
        pd.DataFrame(rows),
        run_id=run_id,
        case_id=str(case["case_id"]),
        case_source=case_source,
        n=int(problem.n),
        d=int(problem.d),
        seed=int(problem.seed),
        algorithm=algorithm,
    )
    raw_dir = output_root / "results" / "raw" / safe_name(str(case["case_id"]))
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{run_id}.csv"
    frame.to_csv(raw_path, index=False)
    summary = summarize(frame, float(task["tol"]))
    summary["raw_path"] = str(raw_path)
    return summary


def make_plots(output_root: Path, traces: pd.DataFrame, summary: pd.DataFrame, tol: float) -> None:
    if traces.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for family, name, ncols in [("synthetic", "capr_synthetic_r_vs_time.png", 4), ("real", "capr_realdata_r_vs_time.png", 3)]:
        sub = traces[traces["benchmark_family"] == family].copy()
        if sub.empty:
            continue
        case_ids = list(dict.fromkeys(sub["case_id"].tolist()))
        nrows = int(math.ceil(len(case_ids) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.1 * ncols, 3.0 * nrows), dpi=170, squeeze=False)
        for ax, case_id in zip(axes.ravel(), case_ids):
            case_frame = sub[sub["case_id"] == case_id]
            for label in [alg["label"] for alg in ALGORITHMS]:
                group = case_frame[case_frame["algorithm_label"] == label].sort_values(["cum_time_sec", "k"], kind="stable")
                if group.empty:
                    continue
                ax.plot(num(group["cum_time_sec"]), num(group["residual_norm"]), label=label, color=COLORS.get(label), linewidth=1.35)
            ax.axhline(tol, color="#666666", linestyle="--", linewidth=0.8, alpha=0.6)
            ax.set_yscale("log")
            ax.set_title(str(case_id).replace("notebook_", "").replace("_superquantile_q0p5_bce_l2_0", ""), fontsize=8.2)
            ax.grid(True, which="both", linestyle=":", linewidth=0.55, alpha=0.55)
        for ax in axes.ravel()[len(case_ids):]:
            ax.axis("off")
        legend_items: dict[str, object] = {}
        for ax in axes.ravel():
            handles, labels = ax.get_legend_handles_labels()
            for handle, label in zip(handles, labels):
                legend_items.setdefault(label, handle)
        labels = list(legend_items)
        handles = [legend_items[label] for label in labels]
        fig.legend(handles, labels, loc="upper center", ncol=min(6, len(labels)), fontsize=8.0, frameon=False)
        fig.supxlabel("time (seconds)")
        fig.supylabel("residual R")
        fig.tight_layout(rect=(0.02, 0.03, 0.98, 0.94))
        fig.savefig(fig_dir / name, bbox_inches="tight")
        plt.close(fig)

    board = summary.groupby(["benchmark_family", "algorithm_label"], as_index=False).agg(
        successes=("success", "sum"),
        median_best=("best_residual", "median"),
        median_time=("trace_time", "median"),
    )
    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=170)
    labels = [f"{row.benchmark_family}:{row.algorithm_label}" for row in board.itertuples(index=False)]
    x = np.arange(len(board))
    ax.bar(x, board["successes"], color=[COLORS.get(str(label).split(":", 1)[-1], "#777777") for label in labels], alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel(f"success count (R <= {tol:.0e})")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.6)
    fig.tight_layout()
    fig.savefig(fig_dir / "capr_leaderboard.png", bbox_inches="tight")
    plt.close(fig)


def collect_existing(output_root: Path, tol: float) -> dict[str, object]:
    raw_files = sorted((output_root / "results" / "raw").glob("*/*.csv"))
    frames = [pd.read_csv(path, low_memory=False) for path in raw_files]
    traces = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    summary_rows = []
    if not traces.empty:
        for _, group in traces.groupby("run_id", sort=False):
            row = summarize(group, tol)
            raw_path = group.get("raw_path", pd.Series([""])).iloc[0] if "raw_path" in group else ""
            row["raw_path"] = raw_path
            summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary["benchmark_family"] = summary["case_source"].map(lambda s: "real" if str(s) == "notebook_realdata" else "synthetic")
    if not traces.empty:
        traces["benchmark_family"] = traces["case_source"].map(lambda s: "real" if str(s) == "notebook_realdata" else "synthetic")
    summary_path = output_root / "results" / "summary" / "capr_benchmark_summary.csv"
    compact_path = output_root / "results" / "summary" / "capr_benchmark_trace_compact.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    compact_cols = [
        col
        for col in [
            "run_id",
            "benchmark_family",
            "case_id",
            "case_source",
            "case_n",
            "case_d",
            "algorithm_key",
            "algorithm_label",
            "method",
            "k",
            "event_type",
            "residual_norm",
            "cum_time_sec",
            "best_residual_so_far",
            "termination_reason",
            "ppa_mu",
            "ppa_residual",
            "ppa_target",
            "ppa_inner_iters",
            "capr_event",
            "capr_actual_G_over_eta",
            "capr_model_iters",
            "capr_warm_start_used",
            "capr_status",
        ]
        if col in traces.columns
    ]
    traces[compact_cols].to_csv(compact_path, index=False) if not traces.empty else pd.DataFrame().to_csv(compact_path, index=False)
    make_plots(output_root, traces, summary, tol)
    manifest = {
        "output_root": str(output_root),
        "runs": int(len(summary)),
        "successes": int(summary["success"].sum()) if "success" in summary else 0,
        "summary_path": str(summary_path),
        "compact_trace_path": str(compact_path),
        "synthetic_figure": str(output_root / "figures" / "capr_synthetic_r_vs_time.png"),
        "real_figure": str(output_root / "figures" / "capr_realdata_r_vs_time.png"),
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs") / "capr_benchmark")
    parser.add_argument("--suite", default="paper")
    parser.add_argument("--families", default="synthetic,real", help="Comma-separated: synthetic,real")
    parser.add_argument("--algorithm-keys", default=",".join(alg["key"] for alg in ALGORITHMS))
    parser.add_argument("--synthetic-case-ids", default=",".join(PPA_CASES + EXP_CASES), help="Comma-separated synthetic case ids")
    parser.add_argument("--real-case-ids", default=",".join(REAL_CASES), help="Comma-separated real-data case ids")
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--max-outer", type=int, default=200)
    parser.add_argument("--max-inner", type=int, default=30000)
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--ppa-n", type=int, default=100)
    parser.add_argument("--ppa-d", type=int, default=20)
    parser.add_argument("--ppa-seed", type=int, default=17)
    parser.add_argument("--rho-e", type=float, default=0.5)
    parser.add_argument("--rho-n", type=float, default=0.9)
    parser.add_argument("--c-pi", type=float, default=10.0)
    parser.add_argument("--cg-rtol", type=float, default=1e-11)
    parser.add_argument("--cg-atol", type=float, default=1e-13)
    parser.add_argument("--forcing-abs-floor", type=float, default=1e-12)
    parser.add_argument("--projector-tol", type=float, default=1e-10)
    parser.add_argument("--max-projector-candidates", type=int, default=128)
    parser.add_argument("--ppa-mu", type=float, default=2e-3)
    parser.add_argument("--ppa-c", type=float, default=0.01)
    parser.add_argument("--ppa-target-rel", type=float, default=0.1)
    parser.add_argument("--ppa-target-summable-eps0", type=float, default=1e-2)
    parser.add_argument("--ppa-target-summable-delta", type=float, default=0.25)
    parser.add_argument("--ppa-max-inner-iters", type=int, default=30)
    parser.add_argument("--ppa-cg-rtol", type=float, default=1e-10)
    parser.add_argument("--ppa-cg-atol", type=float, default=1e-13)
    parser.add_argument("--ppa-retry-max-attempts", type=int, default=5)
    parser.add_argument("--ppa-retry-gamma-mu", type=float, default=2.0)
    parser.add_argument("--ppa-retry-inner-growth", type=float, default=2.0)
    parser.add_argument("--ppa-retry-robust-phase", action="store_true")
    parser.add_argument("--ppa-robust-maxiter", type=int, default=100)
    parser.add_argument("--capr-mu", type=float, default=2e-3)
    parser.add_argument("--capr-mu-floor", type=float, default=1e-8)
    parser.add_argument("--capr-mu-retry-cap", type=float, default=2e-2)
    parser.add_argument("--capr-c-mu", type=float, default=100.0)
    parser.add_argument("--capr-switch-threshold", type=float, default=1e-6)
    parser.add_argument("--capr-switch-c-mu", type=float, default=100.0)
    parser.add_argument("--capr-max-retry", type=int, default=5)
    parser.add_argument("--capr-gamma-mu", type=float, default=2.0)
    parser.add_argument("--capr-inner-budget-growth", type=float, default=2.0)
    parser.add_argument("--capr-eta-profile", default="mixed")
    parser.add_argument("--eta-floor", type=float, default=1e-12)
    parser.add_argument("--capr-theta-rel", type=float, default=0.1)
    parser.add_argument("--capr-theta-mu", type=float, default=0.1)
    parser.add_argument("--capr-theta-quad", type=float, default=10.0)
    parser.add_argument("--capr-summable-c0", type=float, default=1e-2)
    parser.add_argument("--capr-summable-delta", type=float, default=0.25)
    parser.add_argument("--capr-sigma-grid", default="0.0,1e-4,1e-2,1.0")
    parser.add_argument("--capr-max-model-iters", type=int, default=8)
    parser.add_argument("--capr-max-model-ls", type=int, default=20)
    parser.add_argument("--collect-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_root = args.output_root.resolve()
    (output_root / "results" / "raw").mkdir(parents=True, exist_ok=True)
    (output_root / "results" / "summary").mkdir(parents=True, exist_ok=True)
    if args.collect_only:
        print(json.dumps(collect_existing(output_root, float(args.tol)), indent=2), flush=True)
        return 0

    selected_algorithms = {part.strip() for part in str(args.algorithm_keys).split(",") if part.strip()}
    algorithms = [alg for alg in ALGORITHMS if alg["key"] in selected_algorithms]
    missing_algorithms = sorted(selected_algorithms - {alg["key"] for alg in ALGORITHMS})
    if missing_algorithms:
        raise ValueError(f"unknown algorithm keys: {missing_algorithms}")
    families = {part.strip() for part in str(args.families).split(",") if part.strip()}
    cases: list[dict[str, object]] = []
    selected_synthetic_cases = {part.strip() for part in str(args.synthetic_case_ids).split(",") if part.strip()}
    selected_real_cases = {part.strip() for part in str(args.real_case_ids).split(",") if part.strip()}
    if "synthetic" in families:
        for case in build_synthetic_cases(str(args.suite), int(args.ppa_n), int(args.ppa_d), int(args.ppa_seed)):
            if selected_synthetic_cases and str(case["case_id"]) not in selected_synthetic_cases:
                continue
            case = dict(case)
            case["family"] = "synthetic"
            cases.append(case)
    if "real" in families:
        for case in build_real_cases(seed=int(args.seed)):
            if selected_real_cases and case.case_id not in selected_real_cases:
                continue
            cases.append({"family": "real", "case_id": case.case_id, "real_case": case})
    params = base_params(args)
    config = {
        "script": Path(__file__).name,
        "families": sorted(families),
        "cases": [str(case["case_id"]) for case in cases],
        "algorithms": algorithms,
        "tol": args.tol,
        "time_limit": args.time_limit,
        "max_outer": args.max_outer,
        "max_inner": args.max_inner,
        "workers": args.workers,
        "params": params.__dict__,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    (output_root / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    tasks = [
        {
            "case": case,
            "algorithm": alg,
            "output_root": str(output_root),
            "suite": str(args.suite),
            "tol": float(args.tol),
            "params": params.__dict__,
        }
        for case in cases
        for alg in algorithms
    ]
    start = perf_counter()
    summaries: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        future_to_task = {pool.submit(run_one, task): task for task in tasks}
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            case = task["case"]
            alg = task["algorithm"]
            try:
                summary = future.result()
            except Exception as exc:
                summary = {
                    "run_id": f"{safe_name(str(case['case_id']))}__{safe_name(str(alg['key']))}",
                    "case_id": str(case["case_id"]),
                    "case_source": "notebook_realdata" if case["family"] == "real" else str(case.get("case_source", "")),
                    "algorithm_key": alg["key"],
                    "algorithm_label": alg["label"],
                    "method": alg["method"],
                    "success": False,
                    "initial_residual": math.nan,
                    "final_residual": math.nan,
                    "best_residual": math.nan,
                    "time_to_tol": math.nan,
                    "trace_time": math.nan,
                    "outer_iterations": 0,
                    "termination_reason": f"runner_exception:{type(exc).__name__}:{exc}",
                    "raw_path": "",
                }
            summaries.append(summary)
            print(
                f"{summary['case_id']} / {summary['algorithm_label']}: "
                f"best={float(summary.get('best_residual', math.nan)):.3e}, "
                f"success={bool(summary.get('success', False))}, "
                f"term={summary.get('termination_reason', '')}",
                flush=True,
            )
    summary = pd.DataFrame(summaries)
    summary["benchmark_family"] = summary["case_source"].map(lambda s: "real" if str(s) == "notebook_realdata" else "synthetic")
    summary_path = output_root / "results" / "summary" / "capr_benchmark_summary.csv"
    summary.to_csv(summary_path, index=False)
    manifest = collect_existing(output_root, float(args.tol))
    manifest["elapsed_seconds"] = perf_counter() - start
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
