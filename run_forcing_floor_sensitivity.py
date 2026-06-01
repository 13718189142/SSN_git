"""Forcing-floor sensitivity diagnostic for the near-tie top-5% case.

This script is intentionally small.  It reuses existing trace files when they
are already present, runs only missing floor cases, and writes the same raw,
summary, and figure artifacts used in the prior near-tie diagnostics.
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

from full_exp_line.experiments import _update_objective_gaps
from full_exp_line.run_neartie_diagnostics import base_params, focus_spec, make_summary, run_one


METHOD = "hybrid_line_fixed"
SUITE = "near_tie_top05_diagnostics"


def floor_cases() -> list[tuple[str, str, float]]:
    return [
        ("forcingFloor_1e-16", "forcing_floor_1e16_trace.csv", 1e-16),
        ("forcingFloor_1e-14", "forcingFloor_1em14_trace.csv", 1e-14),
        ("forcingFloor_1e-13", "forcingFloor_1em13_trace.csv", 1e-13),
        ("forcingFloor_1e-12", "forcingFloor_1em12_trace.csv", 1e-12),
    ]


def _read_case_if_available(raw_dir: Path, label: str, filename: str) -> pd.DataFrame | None:
    path = raw_dir / filename
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if "diagnostic_label" not in frame:
        return None
    frame = frame[frame["diagnostic_label"].astype(str).eq(label)].copy()
    if frame.empty:
        return None
    return frame


def _read_legacy_eta_case(raw_dir: Path) -> pd.DataFrame | None:
    for filename in ["focus_traces_with_forcing_floor_5lines.csv", "focus_traces.csv"]:
        path = raw_dir / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        if "diagnostic_label" not in frame:
            continue
        frame = frame[
            frame["diagnostic_label"].astype(str).eq("etaN_1e8")
            & frame["method"].astype(str).eq(METHOD)
        ].copy()
        if not frame.empty:
            return frame
    return None


def _write_trace(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _plot_convergence(traces: pd.DataFrame, output_root: Path) -> None:
    output_root.joinpath("figures").mkdir(parents=True, exist_ok=True)
    order = [label for label, _, _ in floor_cases()] + ["etaN_1e8"]
    colors = {
        "forcingFloor_1e-16": "#D55E00",
        "forcingFloor_1e-14": "#0072B2",
        "forcingFloor_1e-13": "#009E73",
        "forcingFloor_1e-12": "#CC79A7",
        "etaN_1e8": "#4D4D4D",
    }
    fig, ax = plt.subplots(figsize=(6.1, 3.75))
    for label in order:
        group = traces[traces["diagnostic_label"].astype(str).eq(label)].copy()
        if group.empty:
            continue
        group = group[group["event_type"].isin(["INIT", "SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK", "STOP", "FAIL"])]
        group = group.sort_values(["k", "cum_time_sec"])
        residual = np.maximum(pd.to_numeric(group["residual_norm"], errors="coerce"), np.finfo(float).tiny)
        ax.plot(
            pd.to_numeric(group["k"], errors="coerce"),
            residual,
            marker="o",
            markersize=2.3,
            linewidth=0.95,
            color=colors.get(label, "#333333"),
            label=label,
        )
    ax.axhline(1e-12, color="#555555", linewidth=0.9, linestyle=(0, (3, 2)))
    ax.set_yscale("log")
    ax.set_xlabel("Outer iteration")
    ax.set_ylabel(r"$\|R(z_k)\|$")
    ax.set_title("Near-tie forcing-floor sensitivity")
    ax.grid(True, which="both", color="#DDDDDD", linewidth=0.5)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(output_root / "figures" / "forcing_floor_sensitivity_convergence.png", dpi=260)
    fig.savefig(output_root / "figures" / "forcing_floor_sensitivity_convergence.pdf")
    plt.close(fig)


def main() -> int:
    output_root = Path("full_exp_line/near_tie_top05_diagnostics").resolve()
    raw_dir = output_root / "results" / "raw"
    summary_dir = output_root / "results" / "summary"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    start = perf_counter()

    frames: list[pd.DataFrame] = []
    ran_cases: list[str] = []
    reused_cases: list[str] = []
    spec = focus_spec()
    base = base_params()
    for label, filename, floor in floor_cases():
        frame = _read_case_if_available(raw_dir, label, filename)
        if frame is not None:
            reused_cases.append(label)
            frames.append(frame)
            continue
        params = replace(base, forcing_abs_floor=floor)
        rows = run_one(spec, METHOD, params, output_root, label)
        _update_objective_gaps(rows)
        frame = pd.DataFrame(rows)
        _write_trace(raw_dir / filename, frame)
        ran_cases.append(label)
        frames.append(frame)

    eta_frame = _read_legacy_eta_case(raw_dir)
    if eta_frame is not None:
        reused_cases.append("etaN_1e8")
        frames.append(eta_frame)

    if not frames:
        raise RuntimeError("No forcing-floor cases were available or runnable.")

    traces = pd.concat(frames, ignore_index=True, sort=False)
    rows = traces.to_dict("records")
    _update_objective_gaps(rows)
    traces = pd.DataFrame(rows)
    _write_trace(raw_dir / "forcing_floor_grid_traces.csv", traces)
    summary = make_summary(traces)
    summary.to_csv(summary_dir / "forcing_floor_grid_summary.csv", index=False)
    _plot_convergence(traces, output_root)

    elapsed = perf_counter() - start
    config = {
        "elapsed_seconds": elapsed,
        "method": METHOD,
        "base_params": base.__dict__,
        "floor_cases": [{"label": label, "forcing_abs_floor": floor} for label, _, floor in floor_cases()],
        "legacy_eta_case": "etaN_1e8 reused from focus traces when present",
        "ran_cases": ran_cases,
        "reused_cases": reused_cases,
        "notes": [
            "Default production setting is forcing_abs_floor=1e-12.",
            "eta_N=1e8 is only a historical ablation showing that terminal linear forcing was the bottleneck.",
        ],
    }
    (output_root / "forcing_floor_sensitivity_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Done: {output_root}")
    print(summary[["diagnostic_label", "success", "final_residual", "forcing_fail_rows", "effective_forcing_fail_rows", "forcing_floor_active_rows"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
