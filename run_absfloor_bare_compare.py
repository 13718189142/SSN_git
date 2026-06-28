"""Compare compatibility absolute floors against the original SSN_0516 bare SSN.

The SSN_0516 bridge is optional and is only imported when the ``ssn0516_bare``
method is requested.  The original sources are expected under
``ADMM-for-rank-based-loss-master/SSN_0516``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
PACKAGE_PARENT = ROOT.parent
ADMM_ROOT = ROOT / "ADMM-for-rank-based-loss-master"
SSN0516_ROOT = ADMM_ROOT / "SSN_0516"
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from full_exp_line.algorithms import AlgorithmParams, run_method  # noqa: E402
from full_exp_line.experiments import ProblemSpec, build_problem, default_params, default_specs  # noqa: E402
from full_exp_line.losses import LogisticLoss, SquaredLoss  # noqa: E402


METHOD_LABELS = {
    "hybrid_default": "Hybrid default",
    "hybrid_precision_abs1e12": "Hybrid precision eps=1e-12",
    "hybrid_abs1e14": "Hybrid eps=1e-14",
    "hybrid_abs1e14_precision": "Hybrid precision eps=1e-14",
    "ssn0516_bare": "SSN_0516 bare",
}
METHOD_COLORS = {
    "hybrid_default": "#0072B2",
    "hybrid_precision_abs1e12": "#56B4E9",
    "hybrid_abs1e14": "#E69F00",
    "hybrid_abs1e14_precision": "#D55E00",
    "ssn0516_bare": "#009E73",
}


def include_problem(spec: ProblemSpec) -> bool:
    problem_id = str(spec.problem_id).lower()
    spectrum = str(spec.spectrum).lower()
    return "maxloss" not in problem_id and "max_loss" not in problem_id and spectrum != "max_loss"


def write_csv_union(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def method_params(method: str, suite: str, *, time_limit: float, max_outer: int, max_inner: int, tol: float) -> AlgorithmParams:
    params = replace(default_params(suite), time_limit=time_limit, max_outer=max_outer, max_inner=max_inner, tol=tol, secondary_tol=tol)
    if method in {"hybrid_abs1e14", "hybrid_abs1e14_precision"}:
        params = replace(params, compat_abs_tol=1e-14)
    if method in {"hybrid_precision_abs1e12", "hybrid_abs1e14_precision"}:
        params = replace(
            params,
            cg_rtol=min(params.cg_rtol, 1e-11),
            cg_atol=min(params.cg_atol, 1e-14),
            forcing_abs_floor=min(params.forcing_abs_floor, 1e-14),
            projector_tol=min(params.projector_tol, 1e-12),
            max_projector_candidates=max(params.max_projector_candidates, 256),
        )
    return params


def import_ssn0516() -> tuple[Any, Any, Any]:
    if not SSN0516_ROOT.exists():
        raise FileNotFoundError(f"SSN_0516 source tree not found: {SSN0516_ROOT}")
    if "numba" not in sys.modules:
        try:
            import numba  # noqa: F401
        except Exception:
            numba_stub = types.ModuleType("numba")

            def jit(*args, **kwargs):
                if args and callable(args[0]) and len(args) == 1 and not kwargs:
                    return args[0]

                def decorator(fn):
                    return fn

                return decorator

            numba_stub.jit = jit
            sys.modules["numba"] = numba_stub
    for item in (str(SSN0516_ROOT), str(ADMM_ROOT)):
        if item not in sys.path:
            sys.path.insert(0, item)
    import torch
    from src.optim.SSN import SemiSmoothNewton
    from src.optim.objectives_SSN import SsnObjective

    torch.set_default_dtype(torch.float64)
    return torch, SemiSmoothNewton, SsnObjective


def make_ssn0516_objective(problem: Any, torch: Any, SsnObjective: Any) -> Any:
    loss = problem.loss
    sigma_asc = np.asarray(problem.sigma, dtype=float)[::-1].copy()

    def weight_function(n: int):
        if n != sigma_asc.size:
            raise ValueError(f"spectrum length mismatch: got n={n}, expected {sigma_asc.size}")
        return torch.from_numpy(sigma_asc.copy()).to(dtype=torch.float64)

    if isinstance(loss, SquaredLoss):
        x_t = torch.from_numpy(np.asarray(loss.A, dtype=float).copy()).to(dtype=torch.float64)
        y_t = torch.from_numpy(np.asarray(loss.b, dtype=float).reshape(-1).copy()).to(dtype=torch.float64)
        return SsnObjective(x_t, y_t, weight_function, loss="squared_error", l2_reg=float(loss.reg), t_step=1.0)
    if isinstance(loss, LogisticLoss):
        x_t = torch.from_numpy(np.asarray(loss.A, dtype=float).copy()).to(dtype=torch.float64)
        y_pm = np.asarray(loss.y, dtype=float).reshape(-1).copy()
        y_t = torch.from_numpy(np.where(y_pm >= 0.0, 1.0, 0.0)).to(dtype=torch.float64)
        return SsnObjective(x_t, y_t, weight_function, loss="binary_cross_entropy", l2_reg=float(loss.reg), t_step=1.0)
    raise TypeError(f"unsupported loss type for SSN_0516 bridge: {type(loss)!r}")


def trace_points_from_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        event = str(row.get("event_type", ""))
        if event not in {"INIT", "SSN_FULL", "EG_FALLBACK", "STOP", "FAIL", "LS_FIRST", "LS_BACKTRACK"}:
            continue
        residual = row.get("residual_norm", row.get("residual_root", math.inf))
        time_value = row.get("cum_time_sec", row.get("time_sec", 0.0))
        out.append(
            {
                "time": float(time_value or 0.0),
                "residual": float(residual),
                "event_type": event,
            }
        )
    return out


def run_hybrid_job(problem: Any, method: str, params: AlgorithmParams, run_dir: Path, report_tol: float) -> dict[str, Any]:
    rows = run_method(problem, "hybrid_full", params, output_dir=run_dir)
    write_csv_union(run_dir / "trace.csv", rows)
    write_csv_union(run_dir / "plot_trace.csv", trace_points_from_rows(rows))
    active = [row for row in rows if str(row.get("event_type", "")) not in {"INIT", "STOP"}]
    residuals = [float(row.get("residual_norm", math.inf)) for row in rows]
    final = rows[-1]
    return {
        "problem_id": problem.problem_id,
        "method": method,
        "method_label": METHOD_LABELS[method],
        "success": bool(min(residuals) <= report_tol),
        "final_residual": float(final.get("residual_norm", math.inf)),
        "min_residual": float(min(residuals)),
        "wall_time": float(final.get("cum_time_sec", math.inf)),
        "iterations": len(active),
        "ssn_steps": sum(str(row.get("event_type", "")) == "SSN_FULL" for row in active),
        "eg_steps": sum(str(row.get("event_type", "")) == "EG_FALLBACK" for row in active),
        "termination_reason": str(final.get("termination_reason") or final.get("event_type", "")),
        "trace_path": str(run_dir / "trace.csv"),
        "plot_trace_path": str(run_dir / "plot_trace.csv"),
    }


def run_ssn0516_bare_job(problem: Any, run_dir: Path, *, time_limit: float, max_iter: int, tol: float, report_tol: float) -> dict[str, Any]:
    torch, SemiSmoothNewton, SsnObjective = import_ssn0516()
    obj = make_ssn0516_objective(problem, torch, SsnObjective)
    w0 = torch.zeros(problem.d, dtype=torch.float64)
    lam0 = obj.get_alg_proj(w0, obj.sigmas.clone())
    ssn = SemiSmoothNewton(obj, mu=0.0, tol=tol, max_iter=max_iter)
    ssn.linesearch = False
    ssn.safeguard = False
    ssn.projection = False
    ssn.start(w0, lam0)

    rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    termination = "max_iter"
    error = ""
    for k in range(max_iter + 1):
        elapsed = time.perf_counter() - start
        try:
            w_np = ssn.w.detach().cpu().numpy().copy()
            lam_np = ssn.lam.detach().cpu().numpy().copy()
            root_res = float(problem.residual_norm(w_np, lam_np))
            native_res = float(obj.get_res_value(ssn.w, ssn.lam))
            finite = bool(np.all(np.isfinite(w_np)) and np.all(np.isfinite(lam_np)) and math.isfinite(root_res))
        except Exception as exc:
            root_res = math.inf
            native_res = math.inf
            finite = False
            error = repr(exc)
        rows.append(
            {
                "problem_id": problem.problem_id,
                "method": "ssn0516_bare",
                "k": int(k),
                "time_sec": float(elapsed),
                "residual_root": root_res,
                "residual_native": native_res,
                "mu": float(ssn.mu) if hasattr(ssn, "mu") else math.nan,
                "event_type": "STOP" if root_res <= tol else "SSN_FULL",
                "finite": finite,
                "error": error,
            }
        )
        if root_res <= tol:
            termination = "residual_tolerance"
            break
        if not finite:
            termination = "nonfinite_or_error"
            break
        if elapsed >= time_limit:
            termination = "time_limit"
            break
        if k == max_iter:
            termination = "max_iter"
            break
        try:
            ssn.step()
        except Exception as exc:
            error = repr(exc)
            termination = "step_error"
            rows.append(
                {
                    "problem_id": problem.problem_id,
                    "method": "ssn0516_bare",
                    "k": int(k + 1),
                    "time_sec": float(time.perf_counter() - start),
                    "residual_root": math.inf,
                    "residual_native": math.inf,
                    "mu": float(ssn.mu) if hasattr(ssn, "mu") else math.nan,
                    "event_type": "FAIL",
                    "finite": False,
                    "error": error,
                }
            )
            break

    write_csv_union(run_dir / "trace.csv", rows)
    write_csv_union(run_dir / "plot_trace.csv", trace_points_from_rows(rows))
    residuals = [float(row["residual_root"]) for row in rows if math.isfinite(float(row["residual_root"]))]
    min_residual = min(residuals) if residuals else math.inf
    final_residual = float(rows[-1]["residual_root"]) if rows else math.inf
    return {
        "problem_id": problem.problem_id,
        "method": "ssn0516_bare",
        "method_label": METHOD_LABELS["ssn0516_bare"],
        "success": bool(min_residual <= report_tol),
        "final_residual": final_residual,
        "min_residual": float(min_residual),
        "wall_time": float(rows[-1]["time_sec"]) if rows else math.inf,
        "iterations": int(rows[-1]["k"]) if rows else 0,
        "ssn_steps": int(rows[-1]["k"]) if rows else 0,
        "eg_steps": 0,
        "termination_reason": termination,
        "trace_path": str(run_dir / "trace.csv"),
        "plot_trace_path": str(run_dir / "plot_trace.csv"),
        "error": error,
    }


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    suite = str(job["suite"])
    problem_id = str(job["problem_id"])
    method = str(job["method"])
    output_root = Path(str(job["output_root"]))
    spec_map = {spec.problem_id: spec for spec in default_specs(suite) if include_problem(spec)}
    problem = build_problem(spec_map[problem_id])
    run_dir = output_root / "runs" / problem_id / method
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if method == "ssn0516_bare":
        summary = run_ssn0516_bare_job(
            problem,
            run_dir,
            time_limit=float(job["time_limit"]),
            max_iter=int(job["bare_max_iter"]),
            tol=float(job["report_tol"]),
            report_tol=float(job["report_tol"]),
        )
    else:
        params = method_params(
            method,
            suite,
            time_limit=float(job["time_limit"]),
            max_outer=int(job["max_outer"]),
            max_inner=int(job["max_inner"]),
            tol=float(job["report_tol"]),
        )
        summary = run_hybrid_job(problem, method, params, run_dir, float(job["report_tol"]))
    summary["wall_time_outer"] = float(time.perf_counter() - started)
    summary["n"] = int(problem.n)
    summary["d"] = int(problem.d)
    summary["seed"] = int(problem.seed)
    summary["loss_type"] = str(problem.metadata.get("loss_type", ""))
    summary["spectrum"] = str(problem.metadata.get("spectrum", ""))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")
    return summary


def read_plot_trace(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [{"time": float(row["time"]), "residual": float(row["residual"])} for row in csv.DictReader(handle)]


def plot_residual_grid(output_root: Path, summary_rows: list[dict[str, Any]], methods: list[str]) -> None:
    problem_ids = sorted({str(row["problem_id"]) for row in summary_rows})
    ncols = 4
    nrows = int(math.ceil(len(problem_ids) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14.0, 2.55 * nrows), sharey=True)
    axes_flat = np.ravel(axes)
    by_key = {(str(row["problem_id"]), str(row["method"])): row for row in summary_rows}
    for ax, problem_id in zip(axes_flat, problem_ids):
        for method in methods:
            row = by_key.get((problem_id, method))
            if not row:
                continue
            points = read_plot_trace(Path(str(row.get("plot_trace_path", ""))))
            if not points:
                continue
            xs = np.array([point["time"] for point in points], dtype=float)
            ys = np.maximum(np.array([point["residual"] for point in points], dtype=float), np.finfo(float).tiny)
            ax.plot(xs, ys, label=METHOD_LABELS[method], color=METHOD_COLORS[method], linewidth=1.0)
        ax.axhline(1e-12, color="0.25", linestyle=":", linewidth=0.8)
        ax.set_yscale("log")
        ax.set_title(problem_id, fontsize=8)
        ax.grid(True, which="major", color="0.88", linewidth=0.55)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.yaxis.set_minor_formatter(NullFormatter())
    for ax in axes_flat[len(problem_ids) :]:
        ax.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(3, len(methods)), frameon=False, fontsize=9)
    fig.supxlabel("time (s)", fontsize=10)
    fig.supylabel("residual R", fontsize=10)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "absfloor_bare_residual_by_time.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "absfloor_bare_residual_by_time.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_leaderboard(output_root: Path, overall_rows: list[dict[str, Any]]) -> None:
    rows = sorted(overall_rows, key=lambda row: (-int(row["success_count"]), float(row["median_min_residual"])))
    fig, ax = plt.subplots(figsize=(9.4, 3.6))
    labels = [str(row["method_label"]) for row in rows]
    values = [int(row["success_count"]) for row in rows]
    bars = ax.bar(labels, values, color=[METHOD_COLORS.get(str(row["method"]), "0.4") for row in rows])
    ax.set_ylabel("successes (R <= 1e-12)")
    ax.set_ylim(0, max(19, max(values, default=0)) + 1)
    ax.grid(True, axis="y", color="0.88", linewidth=0.6)
    ax.tick_params(axis="x", labelrotation=20)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.25, str(value), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig_dir = output_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "absfloor_bare_leaderboard.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "absfloor_bare_leaderboard.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="paper_no_ridge")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/absfloor_bare_compare"))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["hybrid_default", "hybrid_precision_abs1e12", "hybrid_abs1e14", "hybrid_abs1e14_precision", "ssn0516_bare"],
        choices=tuple(METHOD_LABELS),
    )
    parser.add_argument("--problem-ids", nargs="*", default=None)
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--max-outer", type=int, default=4000)
    parser.add_argument("--max-inner", type=int, default=10000)
    parser.add_argument("--bare-max-iter", type=int, default=200000)
    parser.add_argument("--report-tol", type=float, default=1e-12)
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    specs = [spec for spec in default_specs(args.suite) if include_problem(spec)]
    if args.problem_ids:
        requested = set(args.problem_ids)
        specs = [spec for spec in specs if spec.problem_id in requested]
        missing = requested - {spec.problem_id for spec in specs}
        if missing:
            raise ValueError(f"unknown/excluded problem ids: {sorted(missing)}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    run_config = {
        "suite": args.suite,
        "methods": args.methods,
        "time_limit": args.time_limit,
        "max_outer": args.max_outer,
        "max_inner": args.max_inner,
        "bare_max_iter": args.bare_max_iter,
        "report_tol": args.report_tol,
        "problem_count": len(specs),
        "note": "Hybrid eps means AlgorithmParams.compat_abs_tol. Precision additionally sets forcing_abs_floor=1e-14, cg_atol=1e-14, cg_rtol<=1e-11, projector_tol=1e-12.",
    }
    (args.output_root / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    jobs = [
        {
            "suite": args.suite,
            "problem_id": spec.problem_id,
            "method": method,
            "output_root": str(args.output_root),
            "time_limit": args.time_limit,
            "max_outer": args.max_outer,
            "max_inner": args.max_inner,
            "bare_max_iter": args.bare_max_iter,
            "report_tol": args.report_tol,
        }
        for spec in specs
        for method in args.methods
    ]

    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.max_workers))) as pool:
        futures = {pool.submit(run_job, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "problem_id": str(job["problem_id"]),
                    "method": str(job["method"]),
                    "method_label": METHOD_LABELS.get(str(job["method"]), str(job["method"])),
                    "success": False,
                    "final_residual": math.inf,
                    "min_residual": math.inf,
                    "wall_time": math.nan,
                    "iterations": -1,
                    "ssn_steps": 0,
                    "eg_steps": 0,
                    "termination_reason": f"ERROR: {exc}",
                    "trace_path": "",
                    "plot_trace_path": "",
                }
            results.append(result)
            write_csv_union(args.output_root / "summary_live.csv", sorted(results, key=lambda row: (str(row["problem_id"]), str(row["method"]))))
            print(
                f"[{len(results):03d}/{len(jobs):03d}] {result['problem_id']} {result['method']} "
                f"success={result['success']} min={float(result['min_residual']):.3e} "
                f"time={float(result['wall_time']) if math.isfinite(float(result['wall_time'])) else math.nan:.2f}s "
                f"term={result['termination_reason']}",
                flush=True,
            )

    results_sorted = sorted(results, key=lambda row: (str(row["problem_id"]), str(row["method"])))
    write_csv_union(args.output_root / "summary.csv", results_sorted)
    overall_rows = []
    for method in args.methods:
        rows = [row for row in results_sorted if row["method"] == method]
        successes = [row for row in rows if bool(row["success"])]
        overall_rows.append(
            {
                "method": method,
                "method_label": METHOD_LABELS[method],
                "success_count": sum(bool(row["success"]) for row in rows),
                "problem_count": len(rows),
                "median_min_residual": float(np.median([float(row["min_residual"]) for row in rows])) if rows else math.nan,
                "median_wall_time_success": float(np.median([float(row["wall_time"]) for row in successes])) if successes else math.nan,
                "total_eg_steps": sum(int(float(row.get("eg_steps") or 0)) for row in rows),
            }
        )
    write_csv_union(args.output_root / "overall.csv", overall_rows)
    plot_residual_grid(args.output_root, results_sorted, args.methods)
    plot_leaderboard(args.output_root, overall_rows)
    (args.output_root / "elapsed.json").write_text(json.dumps({"elapsed_seconds": time.perf_counter() - started}, indent=2), encoding="utf-8")
    print(f"OUTPUT_ROOT {args.output_root.resolve()}")
    print(json.dumps(overall_rows, indent=2, allow_nan=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
