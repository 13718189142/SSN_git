"""Run tests, experiments, tables, figures, and the numerical-section draft."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from full_exp_line.experiments import default_params, run_main_experiments, run_parameter_sensitivity
from full_exp_line.plotting import make_all_plots
from full_exp_line.tables import write_all_tables
from full_exp_line.tests import run_all_tests
from full_exp_line.write_numerical_section import write_numerical_section


def software_versions() -> dict[str, str]:
    import matplotlib
    import scipy

    try:
        import cvxpy

        cvxpy_version = cvxpy.__version__
    except Exception:
        cvxpy_version = "not installed"
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "cvxpy": cvxpy_version,
    }


def write_readme(output_root: Path, suite: str, elapsed: float, tests: pd.DataFrame) -> None:
    versions = software_versions()
    python_cmd = sys.executable.replace("\\", "\\\\")
    passed = int(tests["passed"].sum()) if not tests.empty else 0
    total = int(len(tests))
    lines = [
        "# Full Restored Line-search Experiments",
        "",
        "This folder is a self-contained numerical experiment bundle generated from `new_hybridssn/prompt.txt`.",
        "It keeps all new code and outputs under `full_exp_line`.",
        "",
        "## Reproduce",
        "",
        "From the workspace root:",
        "",
        "```powershell",
        f"& '{python_cmd}' .\\full_exp_line\\run_all.py --suite default",
        "```",
        "",
        "For a faster smoke run:",
        "",
        "```powershell",
        f"& '{python_cmd}' .\\full_exp_line\\run_all.py --suite quick",
        "```",
        "",
        "For the paper-oriented suite used in this folder:",
        "",
        "```powershell",
        f"& '{python_cmd}' .\\full_exp_line\\run_all.py --suite paper --output-root .\\full_exp_line\\paper_run",
        "```",
        "",
        "## Outputs",
        "",
        "- `results/raw/traces.csv`: long-format per-iteration traces.",
        "- `results/raw/<problem_id>/*.csv`: per-problem, per-method traces.",
        "- `results/raw/line_profiles/*.csv`: line-search profile diagnostics after rejected full steps.",
        "- `results/summary/*.csv`: correctness checks and summary tables.",
        "- `figures/*.png` and `figures/*.pdf`: paper-style figures.",
        "- `tables/*.tex`: booktabs LaTeX tables.",
        "- `numerical_section.tex`: draft section for insertion into the paper.",
        "- `run_config.json`: exact suite configuration.",
        "",
        "## Default Scope",
        "",
        "The default run covers S0/S1 synthetic squared and logistic problems, controlled tie severity, a small scaling sweep, all requested core variants, and compact parameter sensitivity.  The paper suite additionally covers maximum-loss, top-1%, CVaR 0.99, piecewise spectra, multiple near-tie seeds, and scaling up to n=1000 on this desktop.  Both use the paper-facing absolute target residual `1e-12`; larger S2/S3 stress cases are intentionally exposed through the same configuration structure rather than forced into the desktop run.",
        "",
        "CVXPY is optional.  If it is not installed, objective gaps use the best final objective observed across all methods on the same problem as the reference.",
        "",
        "## Validation",
        "",
        f"Correctness tests passed: `{passed}/{total}`.",
        "",
        "## Runtime And Environment",
        "",
        f"- suite: `{suite}`",
        f"- elapsed wall time for this bundle: `{elapsed:.2f}` seconds",
        f"- platform: `{platform.platform()}`",
    ]
    for key, value in versions.items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    output_root.joinpath("README.md").write_text("\n".join(lines), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["quick", "default", "paper", "extended"], default="default")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    start = perf_counter()

    if args.skip_tests:
        tests = pd.DataFrame()
    else:
        print("Running correctness tests...")
        tests = run_all_tests(output_root)
        if not bool(tests["passed"].all()):
            failed = tests[~tests["passed"]]
            print(f"Some correctness tests failed; continuing so diagnostics are still written.\n{failed}")

    print(f"Running {args.suite} experiment suite...")
    params = default_params(args.suite)
    traces = run_main_experiments(output_root, suite=args.suite, params=params)

    if args.skip_sensitivity:
        sensitivity = pd.DataFrame()
    else:
        print("Running compact parameter sensitivity...")
        sensitivity = run_parameter_sensitivity(output_root, default_params("quick"))

    print("Writing tables...")
    tables = write_all_tables(output_root, traces, sensitivity)

    print("Generating figures...")
    make_all_plots(output_root, traces)

    print("Writing numerical section...")
    write_numerical_section(output_root, tables)

    elapsed = perf_counter() - start
    write_readme(output_root, args.suite, elapsed, tests)
    manifest = {
        "suite": args.suite,
        "elapsed_seconds": elapsed,
        "tests_passed": None if tests.empty else bool(tests["passed"].all()),
        "output_root": str(output_root),
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
