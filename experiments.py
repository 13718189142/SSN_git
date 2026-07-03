"""Experiment configuration and batch execution."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import platform
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .algorithms import AlgorithmParams, run_method
from .losses import make_logistic_loss, make_squared_loss
from .spectral import SpectralProblem, make_spectrum


METHOD_LABELS = {
    "eg_only": "EG-only",
    "hybrid_full": "Hybrid-full",
    "hybrid_line_fixed": "Hybrid-line-fixed",
    "hybrid_line_armijo": "Hybrid-line-Armijo",
    "hybrid_line_residual_only": "Residual-only LS",
    "hybrid_line_compat_only": "Compatibility-only LS",
    "hybrid_no_restoration": "No-restoration",
    "hybrid_ppa_one_shot": "Hybrid-SSN-PPA-OneShot",
    "hybrid_ppa_inner": "Hybrid-SSN-PPA-Inner",
    "hybrid_ppa_block_inner": "Hybrid-SSN-PPA-BlockInner",
}

MAIN_METHODS = [
    "eg_only",
    "hybrid_full",
    "hybrid_line_fixed",
    "hybrid_line_armijo",
    "hybrid_line_residual_only",
    "hybrid_line_compat_only",
    "hybrid_no_restoration",
]


@dataclass(frozen=True)
class ProblemSpec:
    problem_id: str
    stage: str
    loss_type: str
    n: int
    d: int
    seed: int
    spectrum: str
    spectrum_value: float | None = None
    kappa: float = 10.0
    outlier_or_flip: float = 0.0
    tau_tie: float = 1e-6
    reg: float = 1e-6
    methods: tuple[str, ...] = tuple(MAIN_METHODS)


def without_quadratic_regularization(specs: Iterable[ProblemSpec]) -> list[ProblemSpec]:
    """Return the same experiment specs for the unregularized theory model."""
    return [replace(spec, reg=0.0) for spec in specs]


def build_problem(spec: ProblemSpec) -> SpectralProblem:
    if spec.loss_type == "squared":
        loss, _ = make_squared_loss(
            spec.n,
            spec.d,
            spec.seed,
            kappa=spec.kappa,
            outlier_frac=spec.outlier_or_flip,
            tau_tie=spec.tau_tie,
            reg=spec.reg,
        )
    elif spec.loss_type == "logistic":
        loss, _ = make_logistic_loss(
            spec.n,
            spec.d,
            spec.seed,
            kappa=spec.kappa,
            flip_frac=spec.outlier_or_flip,
            tau_tie=spec.tau_tie,
            reg=spec.reg,
        )
    else:
        raise ValueError(f"unknown loss type: {spec.loss_type}")
    sigma = make_spectrum(spec.spectrum, spec.n, spec.spectrum_value)
    metadata = {
        "stage": spec.stage,
        "loss_type": spec.loss_type,
        "spectrum": spec.spectrum if spec.spectrum_value is None else f"{spec.spectrum}:{spec.spectrum_value}",
        "kappa": spec.kappa,
        "tau_tie": spec.tau_tie,
        "outlier_or_flip": spec.outlier_or_flip,
        "reg": spec.reg,
    }
    return SpectralProblem(spec.problem_id, loss, sigma, spec.seed, metadata)


def default_specs(suite: str = "default") -> list[ProblemSpec]:
    all_methods = tuple(MAIN_METHODS)
    main_line_methods = ("eg_only", "hybrid_full", "hybrid_line_fixed", "hybrid_line_armijo")
    line_ablation_methods = (
        "hybrid_full",
        "hybrid_line_fixed",
        "hybrid_line_armijo",
        "hybrid_line_residual_only",
        "hybrid_line_compat_only",
    )
    core = [
        ProblemSpec(
            "s0_squared_well_top10",
            "S0",
            "squared",
            60,
            8,
            11,
            "topk",
            0.10,
            kappa=10.0,
            tau_tie=1e-2,
            methods=all_methods,
        ),
        ProblemSpec(
            "s0_squared_neartie_top05",
            "S0",
            "squared",
            70,
            8,
            12,
            "topk",
            0.05,
            kappa=100.0,
            outlier_or_flip=0.05,
            tau_tie=1e-10,
            methods=all_methods,
        ),
        ProblemSpec(
            "s0_logistic_flip_cvar95",
            "S0",
            "logistic",
            80,
            10,
            13,
            "cvar",
            0.95,
            kappa=10.0,
            outlier_or_flip=0.05,
            tau_tie=1e-6,
            methods=all_methods,
        ),
    ]
    if suite == "quick":
        return core[:2]
    if suite == "quick_no_ridge":
        return without_quadratic_regularization(core[:2])

    tie_methods = line_ablation_methods
    tie_sweep = [
        ProblemSpec(
            f"s1_tie_tau_{str(tau).replace('-', 'm').replace('.', 'p')}",
            "S1-tie",
            "squared",
            90,
            10,
            21,
            "topk",
            0.10,
            kappa=100.0,
            outlier_or_flip=0.05,
            tau_tie=tau,
            methods=tie_methods,
        )
        for tau in [0.0, 1e-10, 1e-6, 1e-2]
    ]
    scale_methods = main_line_methods
    scaling = [
        ProblemSpec(
            f"s1_scale_n{n}_d10",
            "S1-scale",
            "squared",
            n,
            10,
            31,
            "exp_decay",
            5.0,
            kappa=10.0,
            tau_tie=1e-6,
            methods=scale_methods,
        )
        for n in [50, 100, 200]
    ]
    if suite == "default":
        return core + tie_sweep + scaling
    if suite == "default_no_ridge":
        return without_quadratic_regularization(core + tie_sweep + scaling)

    if suite in {"paper", "paper_no_ridge"}:
        paper_tie_sweep = [
            ProblemSpec(
                f"s1_tie_tau_{str(tau).replace('-', 'm').replace('.', 'p')}",
                "S1-tie",
                "squared",
                120,
                12,
                21,
                "topk",
                0.10,
                kappa=100.0,
                outlier_or_flip=0.05,
                tau_tie=tau,
                methods=tie_methods,
            )
            for tau in [0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2]
        ]
        spectral_stress = [
            ProblemSpec(
                "s1_squared_maxloss",
                "S1-spectrum",
                "squared",
                140,
                12,
                51,
                "max_loss",
                None,
                kappa=100.0,
                outlier_or_flip=0.10,
                tau_tie=1e-8,
                methods=all_methods,
            ),
            ProblemSpec(
                "s1_squared_top01",
                "S1-spectrum",
                "squared",
                140,
                12,
                52,
                "topk",
                0.01,
                kappa=100.0,
                outlier_or_flip=0.10,
                tau_tie=1e-8,
                methods=all_methods,
            ),
            ProblemSpec(
                "s1_logistic_cvar99",
                "S1-spectrum",
                "logistic",
                140,
                12,
                53,
                "cvar",
                0.99,
                kappa=100.0,
                outlier_or_flip=0.10,
                tau_tie=1e-8,
                methods=all_methods,
            ),
            ProblemSpec(
                "s1_squared_piecewise",
                "S1-spectrum",
                "squared",
                140,
                12,
                54,
                "piecewise",
                None,
                kappa=100.0,
                outlier_or_flip=0.10,
                tau_tie=1e-8,
                methods=all_methods,
            ),
        ]
        multi_seed = [
            ProblemSpec(
                f"s1_neartie_seed{seed}",
                "S1-seed",
                "squared",
                100,
                10,
                seed,
                "topk",
                0.05,
                kappa=100.0,
                outlier_or_flip=0.05,
                tau_tie=1e-10,
                methods=tie_methods,
            )
            for seed in [71, 72, 73]
        ]
        paper_scaling = [
            ProblemSpec(
                f"s1_scale_n{n}_d{d}",
                "S1-scale",
                "squared",
                n,
                d,
                61 + i,
                "exp_decay",
                5.0,
                kappa=10.0,
                tau_tie=1e-6,
                methods=scale_methods,
            )
            for i, (n, d) in enumerate([(100, 10), (200, 10), (500, 20), (1000, 20)])
        ]
        restoration_stress = [
            ProblemSpec(
                "s1_restoration_stress_maxloss",
                "S1-ablation",
                "squared",
                120,
                12,
                81,
                "max_loss",
                None,
                kappa=1e4,
                outlier_or_flip=0.10,
                tau_tie=0.0,
                reg=1e-8,
                methods=all_methods,
            )
        ]
        paper_specs = core + paper_tie_sweep + spectral_stress + multi_seed + paper_scaling + restoration_stress
        if suite == "paper_no_ridge":
            return without_quadratic_regularization(paper_specs)
        return paper_specs

    extended = [
        ProblemSpec(
            "s1_piecewise_outlier",
            "S1",
            "squared",
            120,
            15,
            41,
            "piecewise",
            None,
            kappa=1e2,
            outlier_or_flip=0.10,
            tau_tie=1e-8,
            methods=all_methods,
        ),
        ProblemSpec(
            "s1_maxloss_logistic",
            "S1",
            "logistic",
            120,
            15,
            42,
            "max_loss",
            None,
            kappa=1e2,
            outlier_or_flip=0.10,
            tau_tie=1e-8,
            methods=all_methods,
        ),
    ]
    return core + tie_sweep + scaling + extended


def default_params(suite: str = "default") -> AlgorithmParams:
    if suite in {"quick", "quick_no_ridge"}:
        return AlgorithmParams(max_outer=40, max_inner=1000, time_limit=45.0, tol=1e-12, rho_E=0.5, rho_N=0.9, forcing_abs_floor=1e-12)
    if suite in {"paper", "paper_no_ridge"}:
        return AlgorithmParams(max_outer=90, max_inner=1800, time_limit=90.0, tol=1e-12, rho_E=0.5, rho_N=0.9, forcing_abs_floor=1e-12)
    if suite in {"extended", "extended_no_ridge"}:
        return AlgorithmParams(max_outer=120, max_inner=3000, time_limit=240.0, tol=1e-12, rho_E=0.5, rho_N=0.9, forcing_abs_floor=1e-12)
    return AlgorithmParams(max_outer=80, max_inner=2000, time_limit=120.0, tol=1e-12, rho_E=0.5, rho_N=0.9, forcing_abs_floor=1e-12)


def _hardware_info() -> dict[str, object]:
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "machine": platform.machine(),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _update_objective_gaps(rows: list[dict[str, object]]) -> None:
    frame = pd.DataFrame(rows)
    refs = frame.groupby("problem_id")["objective"].min().to_dict()
    for row in rows:
        ref = refs.get(row["problem_id"])
        if ref is None:
            row["objective_gap"] = np.nan
        else:
            row["objective_gap"] = max(float(row["objective"]) - float(ref), 0.0)


def run_main_experiments(output_root: Path, suite: str = "default", params: AlgorithmParams | None = None) -> pd.DataFrame:
    output_root.mkdir(parents=True, exist_ok=True)
    params = params or default_params(suite)
    specs = default_specs(suite)
    all_rows: list[dict[str, object]] = []
    config = {
        "suite": suite,
        "params": params.__dict__,
        "methods": MAIN_METHODS,
        "problem_count": len(specs),
        "hardware": _hardware_info(),
    }
    (output_root / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for spec in specs:
        problem = build_problem(spec)
        problem_dir = output_root / "results" / "raw" / spec.problem_id
        problem_dir.mkdir(parents=True, exist_ok=True)
        for method in spec.methods:
            method_params = params
            if method == "eg_only":
                method_params = replace(params, rho_E=params.rho_E)
            rows = run_method(problem, method, method_params, output_root)
            for row in rows:
                row["method_label"] = METHOD_LABELS.get(method, method)
                row["suite"] = suite
            _write_csv(problem_dir / f"{spec.problem_id}_{method}.csv", rows)
            all_rows.extend(rows)

    _update_objective_gaps(all_rows)
    traces = pd.DataFrame(all_rows)
    traces_path = output_root / "results" / "raw" / "traces.csv"
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    traces.to_csv(traces_path, index=False)
    return traces


def run_parameter_sensitivity(output_root: Path, base_params: AlgorithmParams | None = None) -> pd.DataFrame:
    base_params = base_params or default_params("quick")
    spec = ProblemSpec(
        "sensitivity_neartie",
        "S1-sensitivity",
        "squared",
        70,
        8,
        77,
        "topk",
        0.05,
        kappa=100.0,
        outlier_or_flip=0.05,
        tau_tie=1e-10,
        methods=("hybrid_line_fixed",),
    )
    problem = build_problem(spec)
    budgeted = replace(base_params, max_outer=45, max_inner=1000, time_limit=35.0, tol=1e-12)
    sweeps: list[tuple[str, float, str, AlgorithmParams]] = []
    for value in [1e-2, 1e-1, 1.0, 10.0, 1e2]:
        sweeps.append(("c_pi", value, "hybrid_line_fixed", replace(budgeted, c_pi=value)))
    for value in [0.25, 0.5, 0.8]:
        sweeps.append(("gamma", value, "hybrid_line_fixed", replace(budgeted, gamma=value)))
    for value in [5, 10, 20]:
        sweeps.append(("m_ls", float(value), "hybrid_line_fixed", replace(budgeted, m_ls=int(value))))
    for value in [0.1, 0.3, 0.5, 0.8, 0.9]:
        sweeps.append(("rho_N", value, "hybrid_line_fixed", replace(budgeted, rho_N=value)))
    for value in [0.1, 1.0, 10.0]:
        sweeps.append(("theta0", value, "hybrid_line_fixed", replace(budgeted, theta0=value, use_adaptive_theta=True)))
    for value in [0.1, 1.0, 10.0]:
        sweeps.append(("fixed_mu_scale", value, "hybrid_line_fixed", replace(budgeted, use_adaptive_theta=False, mu_scale=value)))
    for value in [1e-4, 1e-3, 1e-2]:
        sweeps.append(("eta_ls", value, "hybrid_line_armijo", replace(budgeted, eta_ls=value)))

    all_rows: list[dict[str, object]] = []
    for name, value, method, params in sweeps:
        rows = run_method(problem, method, params, output_root)
        for row in rows:
            row["sweep_parameter"] = name
            row["sweep_value"] = value
            row["method_label"] = METHOD_LABELS[method]
        all_rows.extend(rows)
    _update_objective_gaps(all_rows)
    frame = pd.DataFrame(all_rows)
    path = output_root / "results" / "raw" / "parameter_sensitivity_traces.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame
