"""Summary tables for the full_exp_line experiment bundle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ACTIVE_EVENTS = {"SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK"}


def _active(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["event_type"].isin(ACTIVE_EVENTS)].copy()


def _final_rows(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (_, _), group in frame.groupby(["problem_id", "method"], sort=False):
        rows.append(group.sort_values(["cum_time_sec", "k"]).iloc[-1])
    return pd.DataFrame(rows)


def _eg_status_counts(group: pd.DataFrame) -> dict[str, int]:
    eg = group[group["event_type"] == "EG_FALLBACK"]
    status = eg.get("eg_fallback_status", pd.Series(dtype=object)).astype(str)
    return {
        "eg_fallback_successes": int(status.eq("EG_FALLBACK_SUCCESS").sum()),
        "eg_fallback_max_inner": int(status.eq("EG_FALLBACK_MAX_INNER").sum()),
        "eg_fallback_time_limit": int(status.eq("EG_FALLBACK_TIME_LIMIT").sum()),
        "eg_fallback_numerical_stagnation": int(status.eq("EG_FALLBACK_NUMERICAL_STAGNATION").sum()),
        "eg_fallback_nonfinite": int(status.eq("EG_FALLBACK_NONFINITE").sum()),
        "eg_fallback_other_stops": int(
            (
                status.ne("")
                & ~status.isin(
                    [
                        "EG_FALLBACK_SUCCESS",
                        "EG_FALLBACK_MAX_INNER",
                        "EG_FALLBACK_TIME_LIMIT",
                        "EG_FALLBACK_NUMERICAL_STAGNATION",
                        "EG_FALLBACK_NONFINITE",
                    ]
                )
            ).sum()
        ),
    }


def _numeric_median(frame: pd.DataFrame, column: str) -> float:
    if column not in frame:
        return np.nan
    return float(pd.to_numeric(frame[column], errors="coerce").median())


def _numeric_sum(frame: pd.DataFrame, column: str) -> int:
    if column not in frame:
        return 0
    return int(pd.to_numeric(frame[column], errors="coerce").fillna(0).sum())


def _numeric_min(frame: pd.DataFrame, column: str) -> float:
    if column not in frame:
        return np.nan
    return float(pd.to_numeric(frame[column], errors="coerce").min())


def _numeric_max(frame: pd.DataFrame, column: str) -> float:
    if column not in frame:
        return np.nan
    return float(pd.to_numeric(frame[column], errors="coerce").max())


def _bool_count(frame: pd.DataFrame, column: str) -> int:
    if column not in frame:
        return 0
    return int(frame[column].astype(str).str.lower().isin(["true", "1"]).sum())


def main_performance_table(traces: pd.DataFrame) -> pd.DataFrame:
    active = _active(traces)
    finals = _final_rows(traces)
    rows = []
    for _, final in finals.iterrows():
        mask = (active["problem_id"] == final["problem_id"]) & (active["method"] == final["method"])
        group = active[mask]
        total = max(len(group), 1)
        target = float(final.get("target_residual", 1e-12))
        row = {
            "problem_id": final["problem_id"],
            "stage": final.get("stage", ""),
            "loss_type": final.get("loss_type", ""),
            "spectrum": final.get("spectrum", ""),
            "n": final.get("n", ""),
            "d": final.get("d", ""),
            "tau_tie": final.get("tau_tie", ""),
            "method": final["method"],
            "method_label": final.get("method_label", final["method"]),
            "target_residual": target,
            "success": bool(float(final["residual_norm"]) <= target),
            "final_residual": float(final["residual_norm"]),
            "final_objective_gap": float(final.get("objective_gap", np.nan)),
            "total_time": float(final["cum_time_sec"]),
            "outer_iterations": int((group["event_type"] != "STOP").sum()),
            "total_projection_calls": int(pd.to_numeric(group.get("projection_calls", 0), errors="coerce").fillna(0).sum()),
            "total_cg_iterations": int(pd.to_numeric(group.get("cg_iters", 0), errors="coerce").fillna(0).sum()),
            "total_eg_inner_iterations": int(pd.to_numeric(group.get("eg_inner_iters", 0), errors="coerce").fillna(0).sum()),
            "fraction_full_or_first_ls": float(group["event_type"].isin(["SSN_FULL", "LS_FIRST"]).sum() / total),
            "fraction_backtracked_ls": float((group["event_type"] == "LS_BACKTRACK").sum() / total),
            "fraction_eg_fallback": float((group["event_type"] == "EG_FALLBACK").sum() / total),
            "theory_forcing_fail_rows": int((pd.to_numeric(group.get("linear_forcing_ratio"), errors="coerce") > 1.0).sum()),
            "effective_forcing_fail_rows": int((pd.to_numeric(group.get("linear_forcing_effective_ratio"), errors="coerce") > 1.0).sum()),
            "forcing_floor_active_rows": _bool_count(group, "forcing_floor_active"),
            "max_linear_forcing_ratio": _numeric_max(group, "linear_forcing_ratio"),
            "max_effective_forcing_ratio": _numeric_max(group, "linear_forcing_effective_ratio"),
        }
        row.update(_eg_status_counts(group))
        rows.append(row)
    return pd.DataFrame(rows)


def line_search_mechanism_table(traces: pd.DataFrame) -> pd.DataFrame:
    active = _active(traces)
    methods = ["hybrid_line_fixed", "hybrid_line_armijo"]
    rows = []
    for (problem_id, method), group in active[active["method"].isin(methods)].groupby(["problem_id", "method"], sort=False):
        rejected_full = group[group["full_trial_accepted"].astype(str).str.lower() != "true"]
        rescued = group[group["event_type"] == "LS_BACKTRACK"]
        rows.append(
            {
                "problem_id": problem_id,
                "method": method,
                "full_rejections": int(len(rejected_full)),
                "rescued_by_line_search": int(len(rescued)),
                "rescued_percent": float(100.0 * len(rescued) / max(len(rejected_full), 1)),
                "median_alpha": float(pd.to_numeric(rescued.get("alpha"), errors="coerce").median()) if len(rescued) else np.nan,
                "median_j": float(pd.to_numeric(rescued.get("line_search_j"), errors="coerce").median()) if len(rescued) else np.nan,
                "median_residual_ratio": float(pd.to_numeric(rescued.get("residual_ratio_trial"), errors="coerce").median()) if len(rescued) else np.nan,
                "median_compatibility_ratio": float(pd.to_numeric(rescued.get("compat_ratio"), errors="coerce").median()) if len(rescued) else np.nan,
                "median_effective_compatibility_ratio": float(pd.to_numeric(rescued.get("compat_effective_ratio"), errors="coerce").median()) if len(rescued) else np.nan,
                "eg_fallbacks": int((group["event_type"] == "EG_FALLBACK").sum()),
                **_eg_status_counts(group),
            }
        )
    return pd.DataFrame(rows)


def ablation_table(traces: pd.DataFrame) -> pd.DataFrame:
    table = main_performance_table(traces)
    ablation_methods = ["hybrid_full", "hybrid_line_fixed", "hybrid_line_armijo", "hybrid_line_residual_only", "hybrid_no_restoration", "eg_only"]
    out = table[table["method"].isin(ablation_methods)].copy()
    active = _active(traces)
    spd = (
        active.groupby(["problem_id", "method"], dropna=False)["spd_probe_min"]
        .apply(lambda s: pd.to_numeric(s, errors="coerce").min())
        .reset_index(name="min_spd_probe")
    )
    out = out.merge(spd, on=["problem_id", "method"], how="left")
    out["reported_failure"] = out["method"].eq("hybrid_no_restoration") & (out["min_spd_probe"].fillna(1.0) <= 1e-12)
    return out


def parameter_sensitivity_table(sensitivity_traces: pd.DataFrame) -> pd.DataFrame:
    if sensitivity_traces.empty:
        return pd.DataFrame()
    active = _active(sensitivity_traces)
    rows = []
    for (param, value), group in sensitivity_traces.groupby(["sweep_parameter", "sweep_value"], sort=False):
        active_group = active[(active["sweep_parameter"] == param) & (active["sweep_value"] == value)]
        final = group.sort_values(["cum_time_sec", "k"]).iloc[-1]
        rows.append(
            {
                "parameter": param,
                "value": value,
                "method": final.get("method", ""),
                "method_label": final.get("method_label", final.get("method", "")),
                "final_residual": float(final["residual_norm"]),
                "total_time": float(final["cum_time_sec"]),
                "outer_iterations": int(len(active_group)),
                "line_backtracks": int((active_group["event_type"] == "LS_BACKTRACK").sum()),
                "eg_fallbacks": int((active_group["event_type"] == "EG_FALLBACK").sum()),
                **_eg_status_counts(active_group),
                "median_alpha": float(pd.to_numeric(active_group.get("alpha"), errors="coerce").median()),
                "default": bool(
                    (param == "c_pi" and float(value) == 1.0)
                    or (param == "gamma" and float(value) == 0.5)
                    or (param == "m_ls" and float(value) == 10.0)
                    or (param == "rho_N" and float(value) == 0.9)
                    or (param == "theta0" and float(value) == 1.0)
                ),
            }
        )
    return pd.DataFrame(rows)


def _to_latex(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = df.to_latex(index=False, escape=True, longtable=False, caption=caption, label=label, float_format=lambda x: f"{x:.3g}")
    path.write_text(text, encoding="utf-8")


def write_all_tables(output_root: Path, traces: pd.DataFrame, sensitivity_traces: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    summary_dir = output_root / "results" / "summary"
    table_dir = output_root / "tables"
    summary_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "main_performance": main_performance_table(traces),
        "line_search_mechanism": line_search_mechanism_table(traces),
        "ablation": ablation_table(traces),
        "parameter_sensitivity": parameter_sensitivity_table(sensitivity_traces if sensitivity_traces is not None else pd.DataFrame()),
    }
    captions = {
        "main_performance": "Main performance summary.",
        "line_search_mechanism": "Line-search rescue mechanism summary.",
        "ablation": "Ablation summary.",
        "parameter_sensitivity": "Parameter sensitivity summary.",
    }
    for name, table in tables.items():
        table.to_csv(summary_dir / f"{name}.csv", index=False)
        if not table.empty:
            compact = table.copy()
            if len(compact) > 30:
                compact = compact.head(30)
            _to_latex(compact, table_dir / f"{name}.tex", captions[name], f"tab:{name}")
    return tables
