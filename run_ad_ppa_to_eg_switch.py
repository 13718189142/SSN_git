"""Run ad with SSN+PPA until a local threshold, then switch to SSN+EG.

This is a narrow diagnostic for the ad notebook case.  The first phase uses
the previously best long-run PPA profile, ``switch 1e-4, c=100``.  Once the
residual reaches a prescribed transition level near 1e-8, the exact in-memory
state is handed to the ordinary ``hybrid_full`` SSN+EG implementation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PACKAGE_PARENT = ROOT.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from full_exp_line.algorithms import AlgorithmParams, run_method
from full_exp_line.run_ad_ppa_mu_compare import (
    PROFILES as PPA_PROFILES,
    add_tail_diagnostics,
    make_ad_case,
    make_base_params,
    params_for_profile,
)
from full_exp_line.run_realdata_algorithm_compare import safe_name


PPA_PROFILE_KEY = "switch_1e-4_mu0p005_c100"
PPA_PROFILE = next(profile for profile in PPA_PROFILES if str(profile["key"]) == PPA_PROFILE_KEY)

SWITCH_PROFILES: tuple[dict[str, object], ...] = (
    {"key": "tr1e-7_eg30k_rho0p5", "transition_tol": 1e-7, "eg_max_inner": 30000, "eg_rho": 0.5},
    {"key": "tr3e-8_eg30k_rho0p5", "transition_tol": 3e-8, "eg_max_inner": 30000, "eg_rho": 0.5},
    {"key": "tr1e-8_eg30k_rho0p5", "transition_tol": 1e-8, "eg_max_inner": 30000, "eg_rho": 0.5},
    {"key": "tr3e-9_eg30k_rho0p5", "transition_tol": 3e-9, "eg_max_inner": 30000, "eg_rho": 0.5},
    {"key": "tr1e-7_eg100k_rho0p5", "transition_tol": 1e-7, "eg_max_inner": 100000, "eg_rho": 0.5},
    {"key": "tr3e-8_eg100k_rho0p5", "transition_tol": 3e-8, "eg_max_inner": 100000, "eg_rho": 0.5},
    {"key": "tr1e-8_eg100k_rho0p5", "transition_tol": 1e-8, "eg_max_inner": 100000, "eg_rho": 0.5},
    {"key": "tr3e-9_eg100k_rho0p5", "transition_tol": 3e-9, "eg_max_inner": 100000, "eg_rho": 0.5},
    {"key": "tr1e-8_eg100k_rho0p2", "transition_tol": 1e-8, "eg_max_inner": 100000, "eg_rho": 0.2},
    {"key": "tr1e-8_eg100k_rho0p8", "transition_tol": 1e-8, "eg_max_inner": 100000, "eg_rho": 0.8},
)

COLORS = {
    "tr1e-7_eg30k_rho0p5": "#4c78a8",
    "tr3e-8_eg30k_rho0p5": "#f58518",
    "tr1e-8_eg30k_rho0p5": "#54a24b",
    "tr3e-9_eg30k_rho0p5": "#e45756",
    "tr1e-7_eg100k_rho0p5": "#72b7b2",
    "tr3e-8_eg100k_rho0p5": "#b279a2",
    "tr1e-8_eg100k_rho0p5": "#9d755d",
    "tr3e-9_eg100k_rho0p5": "#ff9da6",
    "tr1e-8_eg100k_rho0p2": "#bab0ab",
    "tr1e-8_eg100k_rho0p8": "#59a14f",
}


def num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def profile_label(profile: dict[str, object]) -> str:
    return (
        f"switch at {float(profile['transition_tol']):.0e}, "
        f"EG inner={int(profile['eg_max_inner'])}, rho={float(profile['eg_rho']):g}"
    )


def status_write(output_root: Path, key: str, payload: dict[str, object]) -> None:
    status_dir = output_root / "logs" / "status"
    status_dir.mkdir(parents=True, exist_ok=True)
    (status_dir / f"{safe_name(key)}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def phase_trace(rows: list[dict[str, object]], phase: str, time_offset: float, k_offset: int) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["phase"] = phase
    frame["phase_k"] = frame["k"]
    frame["global_k"] = np.arange(k_offset, k_offset + len(frame), dtype=int)
    if "cum_time_sec" in frame:
        frame["phase_cum_time_sec"] = num(frame["cum_time_sec"])
        frame["cum_time_sec"] = frame["phase_cum_time_sec"] + float(time_offset)
    frame["k"] = frame["global_k"]
    return frame


def summarize_trace(frame: pd.DataFrame, profile: dict[str, object], tol: float, raw_path: Path) -> dict[str, object]:
    residual = num(frame["residual_norm"]).replace([np.inf, -np.inf], np.nan)
    times = num(frame["cum_time_sec"]).replace([np.inf, -np.inf], np.nan)
    finite = residual.dropna()
    best = float(finite.min()) if not finite.empty else math.nan
    final = float(residual.dropna().iloc[-1]) if not residual.dropna().empty else math.nan
    initial = float(residual.dropna().iloc[0]) if not residual.dropna().empty else math.nan
    hit = frame.loc[residual <= tol]
    time_to_tol = float(hit["cum_time_sec"].iloc[0]) if not hit.empty else math.nan
    transition_hit = frame[(frame["phase"] == "ppa_switch") & (residual <= float(profile["transition_tol"]))]
    transition_time = float(transition_hit["cum_time_sec"].iloc[0]) if not transition_hit.empty else math.nan
    event = frame["event_type"].astype(str) if "event_type" in frame else pd.Series(dtype=str)
    last_reason = ""
    if "termination_reason" in frame:
        reasons = frame["termination_reason"].astype(str)
        reasons = reasons[(reasons != "") & (reasons.str.lower() != "nan")]
        if not reasons.empty:
            last_reason = str(reasons.iloc[-1])
    ppa_phase = frame[frame["phase"] == "ppa_switch"]
    eg_phase = frame[frame["phase"] == "hybrid_eg"]
    return {
        "run_id": str(frame["run_id"].iloc[0]) if "run_id" in frame and len(frame) else "",
        "case_id": str(frame["case_id"].iloc[0]) if "case_id" in frame and len(frame) else "",
        "algorithm_key": "ssn_ppa_then_eg",
        "algorithm_label": "SSN+PPA -> SSN+EG",
        "profile_key": str(profile["key"]),
        "profile_label": profile_label(profile),
        "transition_tol": float(profile["transition_tol"]),
        "eg_max_inner": int(profile["eg_max_inner"]),
        "eg_rho": float(profile["eg_rho"]),
        "success": bool(best <= tol) if math.isfinite(best) else False,
        "initial_residual": initial,
        "final_residual": final,
        "best_residual": best,
        "time_to_tol": time_to_tol,
        "transition_time": transition_time,
        "trace_time": float(times.max()) if not times.dropna().empty else math.nan,
        "outer_iterations": int(len(frame)),
        "termination_reason": last_reason,
        "phase1_final_residual": float(num(ppa_phase["residual_norm"]).dropna().iloc[-1]) if not ppa_phase.empty else math.nan,
        "phase1_best_residual": float(num(ppa_phase["residual_norm"]).min()) if not ppa_phase.empty else math.nan,
        "phase2_final_residual": float(num(eg_phase["residual_norm"]).dropna().iloc[-1]) if not eg_phase.empty else math.nan,
        "phase2_best_residual": float(num(eg_phase["residual_norm"]).min()) if not eg_phase.empty else math.nan,
        "accepted_ssn_steps": int((event == "SSN_FULL").sum()),
        "accepted_eg_steps": int((event == "EG_FALLBACK").sum()),
        "accepted_ppa_steps": int((event == "PPA_FALLBACK").sum()),
        "fail_steps": int((event == "FAIL").sum()),
        "raw_path": str(raw_path),
    }


def run_one(task: dict[str, object]) -> dict[str, object]:
    profile = dict(task["profile"])
    output_root = Path(str(task["output_root"]))
    case = make_ad_case(seed=int(task["seed"]))
    problem = make_problem_for_case(case)
    base_params = AlgorithmParams(**task["base_params"])
    key = str(profile["key"])
    run_id = f"{safe_name(case.case_id)}__ssn_ppa_then_eg__{safe_name(key)}"
    status_write(output_root, key, {"status": "started", "run_id": run_id, "profile": profile})

    total_deadline = perf_counter() + float(task["time_limit"])
    ppa_time_limit = min(float(task["ppa_time_limit"]), max(1.0, total_deadline - perf_counter()))
    ppa_params = params_for_profile(base_params, PPA_PROFILE)
    ppa_params = replace(
        ppa_params,
        tol=float(profile["transition_tol"]),
        time_limit=ppa_time_limit,
        max_outer=int(task["max_outer"]),
        max_inner=int(task["max_inner"]),
    )
    phase1_state: dict[str, np.ndarray] = {}
    phase1_rows = run_method(problem, "hybrid_ppa_repair", ppa_params, final_state=phase1_state)
    phase1_frame = phase_trace(phase1_rows, "ppa_switch", 0.0, 0)
    phase1_frame = add_tail_diagnostics(phase1_frame)
    phase1_best = float(num(phase1_frame["residual_norm"]).min())
    phase1_final = float(num(phase1_frame["residual_norm"]).dropna().iloc[-1])
    phase1_time = float(num(phase1_frame["cum_time_sec"]).dropna().max())
    status_write(
        output_root,
        key,
        {
            "status": "phase1_done",
            "run_id": run_id,
            "phase1_best_residual": phase1_best,
            "phase1_final_residual": phase1_final,
            "phase1_time": phase1_time,
            "transition_tol": float(profile["transition_tol"]),
        },
    )

    frames = [phase1_frame]
    if phase1_final <= float(profile["transition_tol"]) and "w" in phase1_state and "lam" in phase1_state:
        remaining = max(1.0, total_deadline - perf_counter())
        eg_params = replace(
            base_params,
            tol=float(task["tol"]),
            time_limit=remaining,
            max_outer=int(task["max_outer"]),
            max_inner=int(profile["eg_max_inner"]),
            rho_E=float(profile["eg_rho"]),
        )
        phase2_state: dict[str, np.ndarray] = {}
        phase2_rows = run_method(
            problem,
            "hybrid_full",
            eg_params,
            initial_w=phase1_state["w"],
            initial_lam=phase1_state["lam"],
            restore_initial=False,
            final_state=phase2_state,
        )
        phase2_frame = phase_trace(phase2_rows, "hybrid_eg", phase1_time, len(phase1_frame))
        phase2_frame = add_tail_diagnostics(phase2_frame)
        frames.append(phase2_frame)
    else:
        status_write(
            output_root,
            key,
            {
                "status": "phase1_failed_before_transition",
                "run_id": run_id,
                "phase1_best_residual": phase1_best,
                "phase1_final_residual": phase1_final,
                "transition_tol": float(profile["transition_tol"]),
            },
        )

    frame = pd.concat(frames, ignore_index=True, sort=False)
    frame["run_id"] = run_id
    frame["case_id"] = case.case_id
    frame["case_source"] = "notebook_realdata"
    frame["case_n"] = int(case.X_train.shape[0])
    frame["case_d"] = int(case.X_train.shape[1])
    frame["case_seed"] = int(task["seed"])
    frame["algorithm_key"] = "ssn_ppa_then_eg"
    frame["algorithm_label"] = "SSN+PPA -> SSN+EG"
    frame["profile_key"] = key
    frame["profile_label"] = profile_label(profile)
    frame["transition_tol"] = float(profile["transition_tol"])
    frame["eg_max_inner"] = int(profile["eg_max_inner"])
    frame["eg_rho"] = float(profile["eg_rho"])

    raw_dir = output_root / "results" / "raw" / case.case_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"ssn_ppa_then_eg__{safe_name(key)}.csv"
    frame["raw_path"] = str(raw_path)
    frame.to_csv(raw_path, index=False)
    summary = summarize_trace(frame, profile, float(task["tol"]), raw_path)
    status_write(output_root, key, {"status": "done", "summary": summary})
    return summary


def make_problem_for_case(case):
    # Import lazily so worker process start-up stays small and mirrors the
    # original real-data runner.
    from full_exp_line.run_realdata_algorithm_compare import make_problem

    return make_problem(case)


def make_plots(output_root: Path, traces: pd.DataFrame, summary: pd.DataFrame, tol: float) -> None:
    if traces.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.4, 5.8), dpi=170)
    for key, group in traces.groupby("profile_key", sort=False):
        group = group.sort_values(["cum_time_sec", "k"], kind="stable")
        label = str(group["profile_label"].iloc[0])
        color = COLORS.get(str(key))
        ax.plot(num(group["cum_time_sec"]), num(group["residual_norm"]), label=label, color=color, linewidth=1.55)
        switches = group[(group["phase"] == "hybrid_eg") & (group["event_type"] == "INIT")]
        if not switches.empty:
            ax.scatter(
                num(switches["cum_time_sec"]),
                num(switches["residual_norm"]),
                marker="D",
                s=38,
                color=color,
                edgecolors="black",
                linewidths=0.6,
                zorder=7,
            )
        ssn = group[(group["event_type"] == "SSN_FULL") & (group["phase"] == "hybrid_eg")]
        if not ssn.empty:
            ax.scatter(num(ssn["cum_time_sec"]), num(ssn["residual_norm"]), marker="x", s=46, color="black", zorder=8)
    ax.axhline(tol, color="#555555", linestyle="--", linewidth=0.9, alpha=0.65)
    ax.set_yscale("log")
    ax.set_xlabel("time (seconds)")
    ax.set_ylabel("residual R")
    ax.set_title("ad: SSN+PPA switch profile, then SSN+EG after local threshold")
    ax.grid(True, which="both", linestyle=":", linewidth=0.65, alpha=0.55)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker="D", color="black", lw=0, markersize=5))
    labels.append("switch to SSN+EG")
    handles.append(Line2D([0], [0], marker="x", color="black", lw=0, markersize=6))
    labels.append("accepted SSN in EG phase")
    ax.legend(handles, labels, fontsize=7.4, loc="best", frameon=True, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(fig_dir / "ad_ppa_to_eg_switch_r_vs_time.png", bbox_inches="tight")
    plt.close(fig)

    board = summary.sort_values("best_residual", kind="stable")
    fig, ax = plt.subplots(figsize=(9.4, 4.8), dpi=170)
    y = np.arange(len(board))
    ax.barh(y, board["best_residual"].astype(float), color=[COLORS.get(str(k), "#777777") for k in board["profile_key"]])
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(board["profile_key"], fontsize=7.4)
    ax.axvline(tol, color="#555555", linestyle="--", linewidth=0.9, alpha=0.65)
    ax.set_xlabel("best residual")
    ax.set_title("ad: best residual by PPA-to-EG switch profile")
    ax.grid(True, axis="x", which="both", linestyle=":", linewidth=0.65, alpha=0.55)
    fig.tight_layout()
    fig.savefig(fig_dir / "ad_ppa_to_eg_switch_best_residual.png", bbox_inches="tight")
    plt.close(fig)


def collect_existing(output_root: Path, profiles: list[dict[str, object]], tol: float, start: float) -> dict[str, object]:
    raw_root = output_root / "results" / "raw"
    frames: list[pd.DataFrame] = []
    for path in raw_root.glob("*/*.csv"):
        frames.append(pd.read_csv(path, low_memory=False))
    traces = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    summary_rows = []
    if not traces.empty:
        profile_map = {str(profile["key"]): profile for profile in profiles}
        for key, group in traces.groupby("profile_key", sort=False):
            profile = profile_map.get(str(key), {"key": str(key), "transition_tol": math.nan, "eg_max_inner": 0, "eg_rho": math.nan})
            raw_path = Path(str(group.get("raw_path", pd.Series([""])).iloc[0])) if "raw_path" in group else Path("")
            summary_rows.append(summarize_trace(group, profile, tol, raw_path))
    summary = pd.DataFrame(summary_rows).sort_values("best_residual", kind="stable") if summary_rows else pd.DataFrame()
    summary_path = output_root / "results" / "summary" / "ad_ppa_to_eg_switch_summary.csv"
    compact_path = output_root / "results" / "summary" / "ad_ppa_to_eg_switch_trace_compact.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    compact_cols = [
        col
        for col in [
            "run_id",
            "case_id",
            "case_n",
            "case_d",
            "algorithm_key",
            "algorithm_label",
            "profile_key",
            "profile_label",
            "phase",
            "phase_k",
            "k",
            "event_type",
            "residual_norm",
            "cum_time_sec",
            "phase_cum_time_sec",
            "best_residual_so_far",
            "q_ratio",
            "C_quadratic_ratio",
            "full_trial_accepted",
            "compat_effective_ratio",
            "reject_reason_full",
            "termination_reason",
            "eg_inner_iters",
            "eg_fallback_status",
            "eg_target_residual",
            "eg_final_ratio",
            "ppa_mu",
            "ppa_residual",
            "ppa_target",
            "ppa_inner_iters",
            "ppa_retry_attempts",
            "ppa_retry_status",
            "transition_tol",
            "eg_max_inner",
            "eg_rho",
        ]
        if col in traces.columns
    ]
    traces[compact_cols].to_csv(compact_path, index=False) if not traces.empty else pd.DataFrame().to_csv(compact_path, index=False)
    make_plots(output_root, traces, summary, tol)
    manifest = {
        "elapsed_seconds": perf_counter() - start,
        "output_root": str(output_root),
        "runs": int(len(summary)),
        "successes": int(summary["success"].sum()) if "success" in summary else 0,
        "summary_path": str(summary_path),
        "compact_trace_path": str(compact_path),
        "figure": str(output_root / "figures" / "ad_ppa_to_eg_switch_r_vs_time.png"),
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs") / "ad_ppa_to_eg_switch")
    parser.add_argument("--profile-keys", default=",".join(str(profile["key"]) for profile in SWITCH_PROFILES))
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--time-limit", type=float, default=28800.0)
    parser.add_argument("--ppa-time-limit", type=float, default=7200.0)
    parser.add_argument("--max-outer", type=int, default=50000000)
    parser.add_argument("--max-inner", type=int, default=30000)
    parser.add_argument("--workers", type=int, default=min(len(SWITCH_PROFILES), os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rho-e", type=float, default=0.5)
    parser.add_argument("--rho-n", type=float, default=0.9)
    parser.add_argument("--c-pi", type=float, default=10.0)
    parser.add_argument("--cg-rtol", type=float, default=1e-11)
    parser.add_argument("--cg-atol", type=float, default=1e-13)
    parser.add_argument("--forcing-abs-floor", type=float, default=1e-12)
    parser.add_argument("--projector-tol", type=float, default=1e-10)
    parser.add_argument("--max-projector-candidates", type=int, default=128)
    parser.add_argument("--ppa-c", type=float, default=0.01)
    parser.add_argument("--ppa-target-rel", type=float, default=0.5)
    parser.add_argument("--ppa-target-summable-eps0", type=float, default=1.0)
    parser.add_argument("--ppa-target-summable-delta", type=float, default=0.1)
    parser.add_argument("--ppa-max-inner-iters", type=int, default=40)
    parser.add_argument("--ppa-cg-rtol", type=float, default=1e-10)
    parser.add_argument("--ppa-cg-atol", type=float, default=1e-13)
    parser.add_argument("--ppa-retry-max-attempts", type=int, default=8)
    parser.add_argument("--ppa-retry-gamma-mu", type=float, default=2.0)
    parser.add_argument("--ppa-retry-inner-growth", type=float, default=2.0)
    parser.add_argument("--ppa-retry-mu-cap", type=float, default=0.002)
    parser.add_argument("--ppa-retry-robust-phase", action="store_true", default=True)
    parser.add_argument("--ppa-no-robust-phase", dest="ppa_retry_robust_phase", action="store_false")
    parser.add_argument("--ppa-robust-maxiter", type=int, default=100)
    parser.add_argument("--ppa-repair-steps", type=int, default=1000)
    parser.add_argument("--collect-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_root = args.output_root.resolve()
    (output_root / "results" / "raw").mkdir(parents=True, exist_ok=True)
    (output_root / "results" / "summary").mkdir(parents=True, exist_ok=True)
    selected = {part.strip() for part in str(args.profile_keys).split(",") if part.strip()}
    profiles = [profile for profile in SWITCH_PROFILES if str(profile["key"]) in selected]
    missing = sorted(selected - {str(profile["key"]) for profile in SWITCH_PROFILES})
    if missing:
        raise ValueError(f"unknown profile keys: {missing}")
    start = perf_counter()
    if args.collect_only:
        manifest = collect_existing(output_root, profiles, float(args.tol), start)
        print(json.dumps(manifest, indent=2), flush=True)
        return 0

    case = make_ad_case(seed=int(args.seed))
    base_params = make_base_params(args)
    config = {
        "script": Path(__file__).name,
        "case": {
            "case_id": case.case_id,
            "n_train": int(case.X_train.shape[0]),
            "d": int(case.X_train.shape[1]),
            "origin": case.origin,
            "weight_function": case.weight_function,
            "args": list(case.args),
            "l2_reg": case.l2_reg,
        },
        "phase1": {"method": "hybrid_ppa_repair", "ppa_profile": PPA_PROFILE},
        "phase2": {"method": "hybrid_full"},
        "profiles": profiles,
        "tol": args.tol,
        "time_limit": args.time_limit,
        "ppa_time_limit": args.ppa_time_limit,
        "max_outer": args.max_outer,
        "max_inner": args.max_inner,
        "workers": args.workers,
        "base_params": base_params.__dict__,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    (output_root / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    tasks = [
        {
            "profile": profile,
            "output_root": str(output_root),
            "seed": int(args.seed),
            "tol": float(args.tol),
            "time_limit": float(args.time_limit),
            "ppa_time_limit": float(args.ppa_time_limit),
            "max_outer": int(args.max_outer),
            "max_inner": int(args.max_inner),
            "base_params": base_params.__dict__,
        }
        for profile in profiles
    ]
    summaries: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        future_to_profile = {pool.submit(run_one, task): task["profile"] for task in tasks}
        for future in as_completed(future_to_profile):
            profile = future_to_profile[future]
            try:
                summary = future.result()
            except Exception as exc:
                summary = {
                    "run_id": f"notebook_ad_superquantile_q0p5_bce_l2_0__ssn_ppa_then_eg__{safe_name(str(profile['key']))}",
                    "case_id": "notebook_ad_superquantile_q0p5_bce_l2_0",
                    "algorithm_key": "ssn_ppa_then_eg",
                    "algorithm_label": "SSN+PPA -> SSN+EG",
                    "profile_key": profile["key"],
                    "profile_label": profile_label(profile),
                    "transition_tol": profile["transition_tol"],
                    "eg_max_inner": profile["eg_max_inner"],
                    "eg_rho": profile["eg_rho"],
                    "success": False,
                    "initial_residual": math.nan,
                    "final_residual": math.nan,
                    "best_residual": math.nan,
                    "time_to_tol": math.nan,
                    "transition_time": math.nan,
                    "trace_time": math.nan,
                    "outer_iterations": 0,
                    "termination_reason": f"runner_exception:{type(exc).__name__}:{exc}",
                    "raw_path": "",
                }
            summaries.append(summary)
            print(
                f"{summary['profile_key']}: best={float(summary.get('best_residual', math.nan)):.3e}, "
                f"final={float(summary.get('final_residual', math.nan)):.3e}, "
                f"success={bool(summary.get('success', False))}, "
                f"switch_t={summary.get('transition_time', math.nan)}, "
                f"eg={summary.get('accepted_eg_steps', '')}, ssn={summary.get('accepted_ssn_steps', '')}, "
                f"term={summary.get('termination_reason', '')}",
                flush=True,
            )

    summary = pd.DataFrame(summaries).sort_values("best_residual", kind="stable")
    summary_path = output_root / "results" / "summary" / "ad_ppa_to_eg_switch_summary.csv"
    summary.to_csv(summary_path, index=False)
    manifest = collect_existing(output_root, profiles, float(args.tol), start)
    print(json.dumps(manifest, indent=2), flush=True)
    if not summary.empty:
        print(summary.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
