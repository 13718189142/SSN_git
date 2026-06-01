"""Publication-style figures for the restored line-search experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter


METHOD_COLORS = {
    "eg_only": "#4D4D4D",
    "hybrid_full": "#0072B2",
    "hybrid_line_fixed": "#009E73",
    "hybrid_line_armijo": "#E69F00",
    "hybrid_line_residual_only": "#56B4E9",
    "hybrid_no_restoration": "#B2182B",
}

METHOD_LABELS = {
    "eg_only": "EG-only",
    "hybrid_full": "Hybrid-full",
    "hybrid_line_fixed": "Hybrid-line-fixed",
    "hybrid_line_armijo": "Hybrid-line-Armijo",
    "hybrid_line_residual_only": "Residual-only LS",
    "hybrid_no_restoration": "No-restoration",
}

EVENT_MARKERS = {
    "SSN_FULL": "o",
    "LS_FIRST": "o",
    "LS_BACKTRACK": "^",
    "EG_FALLBACK": "x",
    "FAIL": "X",
    "STOP": "*",
}

EVENT_LABELS = {
    "LS_FIRST": "LS first",
    "LS_BACKTRACK": "LS backtrack",
    "EG_FALLBACK": "large EG block",
}


def set_science_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 320,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.05,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, output_root: Path, stem: str) -> None:
    out = output_root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ["png", "pdf"]:
        path = out / f"{stem}.{suffix}"
        try:
            fig.savefig(path, bbox_inches="tight", pad_inches=0.045)
        except PermissionError:
            fig.savefig(out / f"{stem}_updated.{suffix}", bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


def _representative_problem(traces: pd.DataFrame) -> str:
    candidates = [p for p in traces["problem_id"].dropna().unique() if "neartie" in str(p)]
    if candidates:
        return str(candidates[0])
    return str(traces["problem_id"].dropna().iloc[0])


def _representative_problems(traces: pd.DataFrame, max_panels: int = 4) -> list[str]:
    """Choose a small set of problem panels that separates the visual story."""
    if traces.empty or "problem_id" not in traces:
        return []
    ids = [str(p) for p in traces["problem_id"].dropna().unique()]
    picks: list[str] = []
    patterns = ["well", "neartie", "maxloss", "cvar99", "piecewise", "tie_tau_1em10", "scale_n500"]
    for pattern in patterns:
        for pid in ids:
            if pattern in pid and pid not in picks:
                picks.append(pid)
                break
        if len(picks) >= max_panels:
            return picks
    for pid in ids:
        if pid not in picks:
            picks.append(pid)
        if len(picks) >= max_panels:
            break
    return picks


def _active_or_stop(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["event_type"].isin(["INIT", "SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK", "FAIL", "STOP"])].copy()


def _sparse_positions(indices: np.ndarray, max_markers: int) -> np.ndarray:
    if indices.size <= max_markers:
        return indices
    positions = np.linspace(0, indices.size - 1, max_markers, dtype=int)
    return np.unique(indices[positions])


def _large_eg_mask(group: pd.DataFrame, max_markers: int = 8) -> np.ndarray:
    """Select only visually important EG fallback blocks for event markers.

    The residual curve still uses every recorded macro point.  This mask only
    controls crosses/markers, following the report style where long EG runs are
    summarized rather than stamped at every macro step.
    """
    events = group["event_type"].astype(str).to_numpy()
    eg_idx = np.flatnonzero(events == "EG_FALLBACK")
    mask = np.zeros(len(group), dtype=bool)
    if eg_idx.size == 0:
        return mask

    inner = pd.to_numeric(group.get("eg_inner_iters", 0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    eg_inner = inner[eg_idx]
    threshold = max(10.0, float(np.nanpercentile(eg_inner, 75.0)))
    large = eg_idx[eg_inner >= threshold]

    # Keep the starts and ends of consecutive EG stretches as orientation
    # anchors, then sparsify the large blocks if there are many.
    anchors: list[int] = []
    for idx in eg_idx:
        if idx == 0 or events[idx - 1] != "EG_FALLBACK":
            anchors.append(idx)
        if idx == len(events) - 1 or events[idx + 1] != "EG_FALLBACK":
            anchors.append(idx)
    chosen = np.unique(np.concatenate([np.asarray(anchors, dtype=int), _sparse_positions(large, max_markers)]))
    mask[chosen] = True
    return mask


def _style_for_method(method: str) -> tuple[str, str]:
    styles = {
        "eg_only": (":", "x"),
        "hybrid_full": ("-", "o"),
        "hybrid_line_fixed": ("--", "s"),
        "hybrid_line_armijo": ("-.", "^"),
        "hybrid_line_residual_only": ((0, (3, 1, 1, 1)), "D"),
        "hybrid_no_restoration": ((0, (1, 1)), "P"),
    }
    return styles.get(method, ("-", "o"))


def _plot_residual_group(ax: plt.Axes, group: pd.DataFrame, x_field: str, method: str, *, markers: bool = True) -> None:
    color = METHOD_COLORS.get(method, "#333333")
    linestyle, default_marker = _style_for_method(method)
    group = group.sort_values(["cum_time_sec", "k"])
    xs = pd.to_numeric(group[x_field], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ys = np.maximum(pd.to_numeric(group["residual_norm"], errors="coerce").to_numpy(dtype=float), np.finfo(float).tiny)
    ax.plot(
        xs,
        np.log10(ys),
        color=color,
        linestyle=linestyle,
        label=METHOD_LABELS.get(method, method),
        alpha=0.95,
        marker=default_marker if markers else None,
        markersize=2.4,
        markevery=max(1, len(group) // 10),
        linewidth=1.15,
    )
    if not markers:
        return
    for event, marker in EVENT_MARKERS.items():
        mask = _event_marker_mask(group, event)
        if mask.any() and event not in {"INIT"}:
            ax.scatter(
                xs[mask],
                np.log10(ys[mask]),
                marker=marker,
                s=14,
                color=color,
                facecolor="white" if marker != "x" else color,
                linewidth=0.7,
                zorder=3,
            )


def _event_marker_mask(group: pd.DataFrame, event: str) -> np.ndarray:
    if event == "EG_FALLBACK":
        return _large_eg_mask(group)
    return group["event_type"].eq(event).to_numpy()


def plot_convergence(traces: pd.DataFrame, output_root: Path, x_field: str, stem: str, xlabel: str) -> None:
    set_science_style()
    problems = _representative_problems(traces, max_panels=4)
    if not problems:
        return
    ncols = 2 if len(problems) > 1 else 1
    nrows = int(np.ceil(len(problems) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.9, 2.65 * nrows), squeeze=False, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.11, top=0.84, hspace=0.35, wspace=0.15)
    seen_methods: list[str] = []
    for ax, problem_id in zip(axes.flat, problems):
        data = _active_or_stop(traces[traces["problem_id"] == problem_id])
        for method, group in data.groupby("method", sort=False):
            _plot_residual_group(ax, group, x_field, method, markers=True)
            if method not in seen_methods:
                seen_methods.append(method)
        ax.set_title(problem_id.replace("_", " "), fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$\log_{10}\|R(z_k)\|$")
        if x_field == "cum_time_sec":
            ax.set_xscale("symlog", linthresh=1e-2)
        ax.grid(True, which="major", color="#DDDDDD", linewidth=0.58)
        ax.grid(True, which="minor", color="#EEEEEE", linewidth=0.32)
    for ax in axes.flat[len(problems) :]:
        ax.axis("off")
    method_handles = [
        Line2D(
            [0],
            [0],
            color=METHOD_COLORS[m],
            linestyle=_style_for_method(m)[0],
            marker=_style_for_method(m)[1],
            markersize=3.2,
            label=METHOD_LABELS.get(m, m),
        )
        for m in seen_methods
    ]
    event_handles = [
        Line2D([0], [0], marker=EVENT_MARKERS[e], linestyle="None", color="#333333", markerfacecolor="white", markersize=4, label=EVENT_LABELS.get(e, e))
        for e in ["LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK"]
    ]
    fig.legend(handles=method_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3)
    fig.legend(handles=event_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=3)
    _save(fig, output_root, stem)


def plot_terminal_zoom(traces: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    problems = _representative_problems(traces, max_panels=3)
    if not problems:
        return
    fig, axes = plt.subplots(1, len(problems), figsize=(3.2 * len(problems), 2.75), squeeze=False, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.18, top=0.78, wspace=0.17)
    for ax, problem_id in zip(axes[0], problems):
        data = _active_or_stop(traces[traces["problem_id"] == problem_id])
        for method, group in data.groupby("method", sort=False):
            group = group.sort_values(["k", "cum_time_sec"])
            if len(group) > 12:
                group = group.tail(12)
            _plot_residual_group(ax, group, "k", method, markers=True)
        ax.set_title(problem_id.replace("_", " "), fontsize=8)
        ax.set_xlabel("Outer iteration")
        ax.set_ylabel(r"$\log_{10}\|R(z_k)\|$")
        ax.grid(True, which="both", color="#DDDDDD", linewidth=0.5)
    handles = [
        Line2D([0], [0], color=METHOD_COLORS[m], linestyle=_style_for_method(m)[0], marker=_style_for_method(m)[1], markersize=3.2, label=METHOD_LABELS.get(m, m))
        for m in traces["method"].drop_duplicates()
    ]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=3)
    _save(fig, output_root, "terminal_convergence_zoom")


def plot_objective_gap(traces: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    problems = _representative_problems(traces, max_panels=3)
    if not problems:
        return
    fig, axes = plt.subplots(1, len(problems), figsize=(3.2 * len(problems), 2.85), squeeze=False, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.18, top=0.78, wspace=0.17)
    seen_methods: list[str] = []
    for ax, problem_id in zip(axes[0], problems):
        data = _active_or_stop(traces[traces["problem_id"] == problem_id])
        for method, group in data.groupby("method", sort=False):
            group = group.sort_values(["cum_time_sec", "k"])
            xs = pd.to_numeric(group["cum_time_sec"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            gap = np.maximum(pd.to_numeric(group["objective_gap"], errors="coerce").fillna(np.nan).to_numpy(dtype=float), 1e-16)
            ax.plot(
                xs,
                np.log10(gap),
                color=METHOD_COLORS.get(method, "#333333"),
                linestyle=_style_for_method(method)[0],
                label=METHOD_LABELS.get(method, method),
            )
            if method not in seen_methods:
                seen_methods.append(method)
        ax.set_xscale("symlog", linthresh=1e-2)
        ax.set_title(problem_id.replace("_", " "), fontsize=8)
        ax.set_xlabel("Wall-clock time (s)")
        ax.set_ylabel(r"$\log_{10}$ objective gap")
        ax.grid(True, color="#DDDDDD", linewidth=0.58)
    handles = [Line2D([0], [0], color=METHOD_COLORS[m], linestyle=_style_for_method(m)[0], label=METHOD_LABELS.get(m, m)) for m in seen_methods]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=3)
    _save(fig, output_root, "objective_gap_by_time")


def plot_event_timeline(traces: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    problem_id = _representative_problem(traces)
    data = traces[(traces["problem_id"] == problem_id) & traces["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK"])]
    code = {"SSN_FULL": 0, "LS_FIRST": 0, "LS_BACKTRACK": 1, "EG_FALLBACK": 2}
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.18, top=0.93)
    for method, group in data.groupby("method", sort=False):
        if method == "eg_only":
            continue
        keep = ~group["event_type"].eq("EG_FALLBACK").to_numpy() | _large_eg_mask(group, max_markers=10)
        group = group[keep]
        xs = pd.to_numeric(group["k"], errors="coerce").to_numpy(dtype=float)
        ys = group["event_type"].map(code).to_numpy(dtype=float)
        ax.plot(xs, ys, color=METHOD_COLORS.get(method, "#333333"), marker="o", markersize=2.4, label=METHOD_LABELS.get(method, method))
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["full/first", "backtracked", "EG"])
    ax.set_xlabel("Outer iteration")
    ax.set_ylabel("Event")
    ax.grid(True, axis="both", color="#DDDDDD", linewidth=0.58)
    ax.legend(frameon=False, ncol=2)
    _save(fig, output_root, "event_timeline")


def plot_acceptance_rates(traces: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    active = traces[traces["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK"])]
    rows = []
    for method, group in active.groupby("method", sort=False):
        total = max(len(group), 1)
        rows.append(
            {
                "method": method,
                "full_first": group["event_type"].isin(["SSN_FULL", "LS_FIRST"]).sum() / total,
                "backtracked": group["event_type"].eq("LS_BACKTRACK").sum() / total,
                "eg": group["event_type"].eq("EG_FALLBACK").sum() / total,
            }
        )
    df = pd.DataFrame(rows)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.26, top=0.88)
    bottom = np.zeros(len(df))
    for col, color, label in [("full_first", "#0072B2", "full/first LS"), ("backtracked", "#E69F00", "backtracked LS"), ("eg", "#4D4D4D", "EG fallback")]:
        values = df[col].to_numpy(dtype=float)
        ax.bar(x, values, bottom=bottom, color=color, label=label, width=0.72)
        bottom += values
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in df["method"]], rotation=25, ha="right")
    ax.set_ylabel("Fraction of outer iterations")
    ax.set_ylim(0, 1.02)
    ax.grid(True, axis="y", color="#DDDDDD", linewidth=0.58)
    ax.legend(frameon=False, ncol=3)
    _save(fig, output_root, "acceptance_rate_bar")


def plot_method_problem_heatmap(traces: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    finals = traces.sort_values(["cum_time_sec", "k"]).groupby(["problem_id", "method"], sort=False).tail(1)
    if finals.empty:
        return
    pivot = finals.pivot_table(index="problem_id", columns="method", values="residual_norm", aggfunc="first")
    methods = [m for m in METHOD_LABELS if m in pivot.columns]
    pivot = pivot[methods]
    values = np.log10(np.maximum(pivot.to_numpy(dtype=float), 1e-16))
    fig_height = max(3.0, 0.23 * len(pivot) + 1.4)
    fig, ax = plt.subplots(figsize=(6.2, fig_height))
    fig.subplots_adjust(left=0.32, right=0.98, bottom=0.17, top=0.94)
    im = ax.imshow(values, aspect="auto", cmap="viridis_r")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([str(p).replace("_", " ") for p in pivot.index])
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], rotation=30, ha="right")
    ax.set_title(r"Final $\log_{10}\|R\|$ by problem and method", fontsize=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.ax.set_ylabel(r"$\log_{10}\|R_{\rm final}\|$", rotation=270, labelpad=12)
    _save(fig, output_root, "method_problem_residual_heatmap")


def plot_line_profiles(output_root: Path) -> None:
    set_science_style()
    profile_dir = output_root / "results" / "raw" / "line_profiles"
    files = sorted(profile_dir.glob("*.csv")) if profile_dir.exists() else []
    if not files:
        return
    df = pd.read_csv(files[0])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.19, top=0.88, wspace=0.32)
    accepted = df["accepted"].astype(str).str.lower().eq("true")
    compat_col = "compat_effective_ratio" if "compat_effective_ratio" in df else "compat_ratio"
    compat_label = (
        r"$\|\delta_\pi(\alpha)\|/(c_\pi\|R(z)\|^2+\epsilon_{\rm abs})$"
        if compat_col == "compat_effective_ratio"
        else r"$\|\delta_\pi(\alpha)\|/\|R(z)\|^2$"
    )
    for ax, col, ylabel in [
        (axes[0], "residual_ratio", r"$\|R(F_{\rm rest}(z+\alpha d))\|/\|R(z)\|$"),
        (axes[1], compat_col, compat_label),
    ]:
        ax.plot(df["alpha"], np.maximum(df[col], np.finfo(float).tiny), color="#0072B2", marker="o", markersize=3)
        if accepted.any():
            ax.scatter(df.loc[accepted, "alpha"], np.maximum(df.loc[accepted, col], np.finfo(float).tiny), color="#E69F00", marker="^", s=30, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", color="#DDDDDD", linewidth=0.5)
    _save(fig, output_root, "line_search_profile")


def plot_compatibility_scatter(traces: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    rows: list[pd.DataFrame] = []
    for (_, _), group in traces.groupby(["problem_id", "method"], sort=False):
        group = group.sort_values(["k", "cum_time_sec"]).copy()
        group["residual_before"] = pd.to_numeric(group["residual_norm"], errors="coerce").shift(1)
        rows.append(group)
    data = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    data = data[data["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK"])].copy()
    data["compat_norm_num"] = pd.to_numeric(data["compat_norm"], errors="coerce")
    data["residual_before_num"] = pd.to_numeric(data["residual_before"], errors="coerce")
    if "compat_effective_ratio" in data:
        data["compat_ratio_num"] = pd.to_numeric(data["compat_effective_ratio"], errors="coerce")
        ratio_label = r"$\log_{10}(\|\delta_\pi\|/(c_\pi\|R(z_k)\|^2+\epsilon_{\rm abs}))$"
        threshold_label = "acceptance threshold"
    else:
        data["compat_ratio_num"] = data["compat_norm_num"] / np.maximum(data["residual_before_num"] ** 2, 1e-300)
        ratio_label = r"$\log_{10}(\|\delta_\pi\|/\|R(z_k)\|^2)$"
        threshold_label = r"$c_\pi=1$"
    data = data[
        np.isfinite(data["compat_ratio_num"])
        & np.isfinite(data["residual_before_num"])
        & (data["compat_ratio_num"] > 0)
        & (data["residual_before_num"] > 0)
    ]
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.16, top=0.92)
    for event, group in data.groupby("event_type", sort=False):
        if event == "EG_FALLBACK":
            group = group[_large_eg_mask(group, max_markers=30)]
            if group.empty:
                continue
        ax.scatter(
            np.log10(np.maximum(group["residual_before_num"].astype(float), 1e-300)),
            np.log10(np.maximum(group["compat_ratio_num"].astype(float), 1e-300)),
            s=14,
            marker=EVENT_MARKERS.get(event, "o"),
            label=event,
            alpha=0.82,
        )
    ax.axhline(0.0, color="#777777", linestyle=(0, (3.0, 2.0)), linewidth=0.65, alpha=0.75)
    ax.text(0.985, 0.0, threshold_label, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6.5, color="#666666")
    ax.set_xlabel(r"$\log_{10}\|R(z_k)\|$ before trial")
    ax.set_ylabel(ratio_label)
    ax.grid(True, color="#DDDDDD", linewidth=0.58)
    ax.legend(frameon=False, ncol=2)
    _save(fig, output_root, "compatibility_scatter")


def plot_tie_severity(traces: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    active = traces[(traces["stage"] == "S1-tie") & traces["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK"])]
    if active.empty:
        return
    rows = []
    for tau, group in active.groupby("tau_tie"):
        total = max(len(group), 1)
        rows.append(
            {
                "tau_tie": float(tau),
                "compat_fail": group["reject_reason_full"].isin(["compatibility", "both"]).sum() / total,
                "line_search": group["event_type"].eq("LS_BACKTRACK").sum() / total,
                "eg": group["event_type"].eq("EG_FALLBACK").sum() / total,
            }
        )
    df = pd.DataFrame(rows).sort_values("tau_tie")
    x = np.maximum(df["tau_tie"].to_numpy(dtype=float), 1e-12)
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.17, top=0.91)
    ax.plot(x, df["compat_fail"], marker="o", color="#0072B2", label="compatibility failure")
    ax.plot(x, df["line_search"], marker="^", color="#E69F00", label="line-search accepted")
    ax.plot(x, df["eg"], marker="x", color="#4D4D4D", label="EG fallback")
    ax.set_xscale("log")
    ax.set_xlabel(r"Tie perturbation $\tau_{\rm tie}$")
    ax.set_ylabel("Fraction")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, which="both", color="#DDDDDD", linewidth=0.58)
    ax.legend(frameon=False)
    _save(fig, output_root, "tie_cutoff_severity")


def plot_scaling(traces: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    active = traces[traces["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK"])].copy()
    finals = traces.sort_values(["cum_time_sec", "k"]).groupby(["problem_id", "method"], sort=False).tail(1)
    active["projection_calls_num"] = pd.to_numeric(active.get("projection_calls", 0), errors="coerce").fillna(0.0)
    active["cg_iters_num"] = pd.to_numeric(active.get("cg_iters", 0), errors="coerce").fillna(0.0)
    totals = (
        active.groupby(["problem_id", "method"], sort=False)[["projection_calls_num", "cg_iters_num"]]
        .sum()
        .reset_index()
        .rename(columns={"projection_calls_num": "total_projection_calls", "cg_iters_num": "total_cg_iters"})
    )
    finals = finals.merge(totals, on=["problem_id", "method"], how="left")
    data = finals[finals["stage"] == "S1-scale"]
    if data.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.86, wspace=0.35)
    metrics = [("cum_time_sec", "Runtime (s)"), ("total_projection_calls", "Total projections"), ("total_cg_iters", "Total CG iters")]
    for ax, (metric, ylabel) in zip(axes, metrics):
        for method, group in data.groupby("method", sort=False):
            group = group.sort_values("n")
            ax.plot(
                group["n"],
                pd.to_numeric(group[metric], errors="coerce"),
                marker=_style_for_method(method)[1],
                linestyle=_style_for_method(method)[0],
                color=METHOD_COLORS.get(method, "#333333"),
                label=METHOD_LABELS.get(method, method),
            )
        ax.set_xscale("log")
        if metric in {"cum_time_sec", "total_projection_calls", "total_cg_iters"}:
            ax.set_yscale("log")
        ax.set_xlabel("$n$")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", color="#DDDDDD", linewidth=0.5)
    axes[0].legend(frameon=False, fontsize=6)
    _save(fig, output_root, "scaling_runtime_projection_cg")


def plot_ablation(traces: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    problems = [p for p in traces["problem_id"].dropna().unique() if "neartie" in str(p) or "well" in str(p)]
    if not problems:
        return
    data = traces[traces["problem_id"].isin(problems) & traces["event_type"].isin(["INIT", "SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK", "STOP", "FAIL"])]
    fig, axes = plt.subplots(1, len(problems), figsize=(3.6 * len(problems), 2.8), squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.18, top=0.82, wspace=0.32)
    for ax, problem in zip(axes[0], problems):
        for method, group in data[data["problem_id"] == problem].groupby("method", sort=False):
            group = group.sort_values(["cum_time_sec", "k"])
            ax.plot(
                pd.to_numeric(group["cum_time_sec"], errors="coerce").fillna(0.0),
                np.maximum(pd.to_numeric(group["residual_norm"], errors="coerce"), np.finfo(float).tiny),
                color=METHOD_COLORS.get(method, "#333333"),
                linestyle=_style_for_method(method)[0],
                label=METHOD_LABELS.get(method, method),
            )
        ax.set_yscale("log")
        ax.set_xscale("symlog", linthresh=1e-2)
        ax.set_title(problem.replace("_", " "), fontsize=8)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(r"$\|R(z_k)\|$")
        ax.grid(True, which="both", color="#DDDDDD", linewidth=0.5)
    axes[0][0].legend(frameon=False, fontsize=6)
    _save(fig, output_root, "ablation_neartie_well")


def plot_adaptive_theta_diagnostics(traces: pd.DataFrame, output_root: Path) -> None:
    set_science_style()
    data = traces[
        traces["method"].isin(["hybrid_full", "hybrid_line_fixed", "hybrid_line_armijo"])
        & traces["event_type"].isin(["SSN_FULL", "LS_FIRST", "LS_BACKTRACK", "EG_FALLBACK", "STOP", "FAIL"])
    ].copy()
    if data.empty:
        return

    available = [str(p) for p in data["problem_id"].dropna().unique()]
    preferred_groups = [
        ["s1_tie_tau_1em10", "s1_tie_tau_1em06", "s1_tie_tau_0p0"],
        ["s1_scale_n100_d10", "s1_scale_n200_d10", "s1_scale_n50_d10"],
    ]
    problems: list[str] = []
    for group in preferred_groups:
        match = next((p for p in group if p in available), None)
        if match is not None:
            problems.append(match)
    if not problems:
        problems = _representative_problems(data, max_panels=2)
    problems = problems[:2]
    if not problems:
        return

    fig, axes = plt.subplots(len(problems), 3, figsize=(7.4, 2.55 * len(problems)), squeeze=False, sharex="row")
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.14, top=0.88, hspace=0.38, wspace=0.28)
    for row, problem_id in enumerate(problems):
        problem_data = data[data["problem_id"].eq(problem_id)]
        for method, group in problem_data.groupby("method", sort=False):
            group = group.sort_values(["k", "cum_time_sec"])
            x = pd.to_numeric(group["k"], errors="coerce").to_numpy(dtype=float)
            residual = pd.to_numeric(group["residual_norm"], errors="coerce").to_numpy(dtype=float)
            theta = pd.to_numeric(group["theta_k"], errors="coerce").to_numpy(dtype=float)
            mu = pd.to_numeric(group["mu_k"], errors="coerce").to_numpy(dtype=float)
            color = METHOD_COLORS.get(method, "#333333")
            label = METHOD_LABELS.get(method, method)
            linestyle = _style_for_method(method)[0]
            axes[row, 0].plot(x, np.maximum(residual, np.finfo(float).tiny), color=color, linestyle=linestyle, label=label)
            axes[row, 1].plot(x, theta, color=color, linestyle=linestyle, label=label)
            axes[row, 2].plot(x, np.maximum(mu, np.finfo(float).tiny), color=color, linestyle=linestyle, label=label)

            floor_mask = group.get("forcing_floor_active", pd.Series(False, index=group.index)).astype(str).str.lower().isin(["true", "1"]).to_numpy()
            if floor_mask.any():
                axes[row, 0].scatter(x[floor_mask], np.maximum(residual[floor_mask], np.finfo(float).tiny), s=14, color=color, marker="s", facecolor="white", linewidth=0.7)

        axes[row, 0].axhline(1e-12, color="#777777", linestyle=(0, (3.0, 2.0)), linewidth=0.7)
        axes[row, 1].axhline(1e3, color="#777777", linestyle=(0, (3.0, 2.0)), linewidth=0.7)
        axes[row, 0].set_yscale("log")
        axes[row, 1].set_yscale("log")
        axes[row, 2].set_yscale("log")
        axes[row, 0].set_ylabel(problem_id.replace("_", " ") + "\n" + r"$\|R(z_k)\|$")
        axes[row, 1].set_ylabel(r"$\theta_k$")
        axes[row, 2].set_ylabel(r"$\mu_k$")
        for ax in axes[row]:
            ax.set_xlabel("Outer iteration")
            ax.grid(True, which="both", color="#DDDDDD", linewidth=0.5)
    axes[0, 0].set_title("Residual")
    axes[0, 1].set_title(r"Adaptive $\theta_k$")
    axes[0, 2].set_title(r"Regularization $\mu_k$")
    handles = [
        Line2D([0], [0], color=METHOD_COLORS[m], linestyle=_style_for_method(m)[0], label=METHOD_LABELS.get(m, m))
        for m in ["hybrid_full", "hybrid_line_fixed", "hybrid_line_armijo"]
        if m in set(data["method"])
    ]
    handles.append(Line2D([0], [0], marker="s", linestyle="None", color="#333333", markerfacecolor="white", markersize=4, label="forcing floor active"))
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4)
    _save(fig, output_root, "adaptive_theta_mu_diagnostics")


def plot_all_problem_residual_curves(traces: pd.DataFrame, output_root: Path, *, max_panels_per_page: int = 6) -> None:
    """Write paged residual-vs-iteration line plots for every problem.

    The main convergence figures intentionally choose representative panels.
    This diagnostic keeps every problem visible so it is easy to inspect descent
    speed and terminal stalls after a full comparison run.
    """
    set_science_style()
    data = _active_or_stop(traces)
    if data.empty or "problem_id" not in data:
        return
    problems = [str(p) for p in data["problem_id"].dropna().unique()]
    if not problems:
        return
    out = output_root / "figures" / "all_problem_residual_curves"
    out.mkdir(parents=True, exist_ok=True)
    for page_start in range(0, len(problems), max_panels_per_page):
        page = problems[page_start : page_start + max_panels_per_page]
        ncols = 2 if len(page) > 1 else 1
        nrows = int(np.ceil(len(page) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 2.45 * nrows), squeeze=False, sharey=True)
        fig.subplots_adjust(left=0.075, right=0.99, bottom=0.11, top=0.88, hspace=0.35, wspace=0.12)
        seen_methods: list[str] = []
        for ax, problem_id in zip(axes.flat, page):
            problem_data = data[data["problem_id"].astype(str).eq(problem_id)]
            for method, group in problem_data.groupby("method", sort=False):
                group = group.sort_values(["k", "cum_time_sec"])
                xs = pd.to_numeric(group["k"], errors="coerce").to_numpy(dtype=float)
                ys = np.maximum(pd.to_numeric(group["residual_norm"], errors="coerce").to_numpy(dtype=float), np.finfo(float).tiny)
                ax.plot(
                    xs,
                    ys,
                    color=METHOD_COLORS.get(method, "#333333"),
                    linestyle=_style_for_method(method)[0],
                    linewidth=1.0,
                    marker=_style_for_method(method)[1],
                    markersize=2.0,
                    markevery=max(1, len(group) // 12),
                    label=METHOD_LABELS.get(method, method),
                )
                if method not in seen_methods:
                    seen_methods.append(method)
            ax.axhline(1e-12, color="#666666", linewidth=0.75, linestyle=(0, (3, 2)))
            ax.set_yscale("log")
            ax.set_title(problem_id.replace("_", " "), fontsize=8)
            ax.set_xlabel("Outer iteration")
            ax.set_ylabel(r"$\|R(z_k)\|$")
            ax.grid(True, which="both", color="#DDDDDD", linewidth=0.5)
        for ax in axes.flat[len(page) :]:
            ax.axis("off")
        handles = [
            Line2D(
                [0],
                [0],
                color=METHOD_COLORS.get(m, "#333333"),
                linestyle=_style_for_method(m)[0],
                marker=_style_for_method(m)[1],
                markersize=3.0,
                label=METHOD_LABELS.get(m, m),
            )
            for m in seen_methods
        ]
        fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3)
        stem = f"all_problem_residual_curves_page_{page_start // max_panels_per_page + 1:02d}"
        fig.savefig(out / f"{stem}.png", dpi=320, bbox_inches="tight", pad_inches=0.045)
        fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.045)
        plt.close(fig)


def make_all_plots(output_root: Path, traces: pd.DataFrame) -> None:
    if traces.empty:
        return
    plot_convergence(traces, output_root, "cum_time_sec", "main_convergence_by_time", "Wall-clock time (s)")
    plot_convergence(traces, output_root, "k", "main_convergence_by_iteration", "Outer iteration")
    plot_all_problem_residual_curves(traces, output_root)
    plot_terminal_zoom(traces, output_root)
    plot_objective_gap(traces, output_root)
    plot_event_timeline(traces, output_root)
    plot_acceptance_rates(traces, output_root)
    plot_method_problem_heatmap(traces, output_root)
    plot_line_profiles(output_root)
    plot_compatibility_scatter(traces, output_root)
    plot_tie_severity(traces, output_root)
    plot_scaling(traces, output_root)
    plot_ablation(traces, output_root)
    plot_adaptive_theta_diagnostics(traces, output_root)
