# Full Restored Line-search Experiments

Code of Hybrid SSN.

This folder is a self-contained numerical experiment bundle generated from `new_hybridssn/prompt.txt`.
It keeps all new code and outputs under `full_exp_line`.

## Reproduce

From the workspace root:

```powershell
& 'C:\\Users\\13781\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe' .\full_exp_line\run_all.py --suite default
```

For a faster smoke run:

```powershell
& 'C:\\Users\\13781\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe' .\full_exp_line\run_all.py --suite quick
```

For the reusable near-tie forcing-floor diagnostic and the five-line comparison
plot:

```powershell
& 'C:\\Users\\13781\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe' -B .\full_exp_line\run_forcing_floor_sensitivity.py
```

For the compact `rho_E` versus theta-setting diagnostic:

```powershell
& 'C:\\Users\\13781\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe' -B .\full_exp_line\run_rhoe_theta_diagnostics.py
```

## Outputs

- `results/raw/traces.csv`: long-format per-iteration traces.
- `results/raw/<problem_id>/*.csv`: per-problem, per-method traces.
- `results/raw/line_profiles/*.csv`: line-search profile diagnostics after rejected full steps.
- `results/summary/*.csv`: correctness checks and summary tables.
- `figures/*.png` and `figures/*.pdf`: paper-style figures.
- `tables/*.tex`: booktabs LaTeX tables.
- `numerical_section.tex`: draft section for insertion into the paper.
- `run_config.json`: exact suite configuration.

The forcing-floor sensitivity script writes to
`near_tie_top05_diagnostics/results/raw/forcing_floor_grid_traces.csv`,
`near_tie_top05_diagnostics/results/summary/forcing_floor_grid_summary.csv`,
and `near_tie_top05_diagnostics/figures/forcing_floor_sensitivity_convergence.{png,pdf}`.

The `rho_E`/theta diagnostic writes to
`rhoe_theta_diagnostics/results/raw/rhoe_theta_traces.csv`,
`rhoe_theta_diagnostics/results/summary/rhoe_theta_summary.csv`, and
`rhoe_theta_diagnostics/figures/rhoe_theta_{convergence,event_mix,final_residual}.{png,pdf}`.

## Default Scope

The default run covers S0/S1 synthetic squared and logistic problems, controlled tie severity, a small scaling sweep, all requested core variants, and compact parameter sensitivity.  It uses the paper-facing absolute target residual `1e-12`, with long step/time budgets; larger S2/S3 cases are intentionally exposed through the same configuration structure rather than forced into the default desktop run.  The current working default uses `rho_N = 0.9` to make restored SSN trials less strict than the original prompt's `0.5` setting, while keeping `rho_E = 0.5` so each EG fallback block still makes a substantial macro reduction.

The recommended primary method for paper-facing experiments is
`hybrid_line_fixed` with adaptive theta:
`use_adaptive_theta = true`, `rho_N = 0.9`, `rho_E = 0.5`,
`eta_N = 1`, `forcing_abs_floor = 1e-12`, `compat_abs_tol = 1e-14`,
`projector_tol = 1e-10`, and `tol = 1e-12`.  `rho_E = 0.8` is a reasonable
loose-EG diagnostic setting to compare, but `rho_E = 0.9` or `0.95` should not
be made the default without broader evidence.

The current default also uses `forcing_abs_floor = 1e-12` for SSN linear forcing acceptance:
`linear_residual_abs <= max(eta_N * r_k^2, forcing_abs_floor)`.  The original theoretical forcing bound and ratio remain logged as `linear_forcing_bound` and `linear_forcing_ratio`; the actual numerical test is logged as `linear_forcing_effective_bound`, `linear_forcing_effective_ratio`, and `forcing_floor_active`.

EG fallback now logs an explicit `eg_fallback_status`, so `EG_FALLBACK` macro events can be separated into successful macro reductions, max-inner stops, time limits, nonfinite stops, and numerical stagnation.  Compatibility diagnostics also include `compat_effective_ratio = ||delta_pi|| / (c_pi * r_k^2 + compat_abs_tol)`, which is the stable ratio against the actual acceptance threshold.

HS-Jacobian candidates now follow the paper logic on the projection routine's
current sorting branch.  At `u = lambda + losses(w)`, the code computes the
active prefix cuts and the KKT multiplier support, then enumerates every cut set
`K` satisfying `support(nu) subset K subset active_cuts`.  The old
`current`/`vertex_like`/`full_face` candidates are kept only as
`legacy_candidate_projectors` for historical comparison; the main algorithms do
not use them.  Exact equal-value tie groups still use the stable sorting branch
chosen by `project_permutahedron`; enumerating all tie permutations would be a
small-scale debug extension because it can grow factorially.

Method roles:

- `hybrid_line_fixed`: primary method.
- `hybrid_full`: full-step SSN baseline.
- `hybrid_line_armijo`: descent-quality diagnostic, not the default main method.
- `eg_only`: robust but usually slow baseline.
- `hybrid_line_residual_only` and `hybrid_no_restoration`: ablations only.

For current SSN+PPA experiments, use the tuned fixed-mu certified retry profile
documented in `ppa_variants_readme.md`.  The historical `L=5` repair run is a
repair-length diagnostic, not the default SSN+PPA comparison.

CVXPY is optional.  If it is not installed, objective gaps use the best final objective observed across all methods on the same problem as the reference.

## Validation

Latest lightweight correctness tests passed: `72/72`.

The saved full-suite summaries and figures may predate the current
`rho_N = 0.9` and `forcing_abs_floor = 1e-12` defaults.  Rerun the desired
suite before quoting numerical results for the new mechanism.

## Runtime And Environment

- suite: no full rerun after rho 0.9 and forcing-floor default edits
- elapsed wall time for the latest validation: lightweight tests
- platform: `Windows-11-10.0.26200-SP0`
- python: `3.14.2`
- numpy: `2.4.0`
- pandas: `2.3.3`
- scipy: `1.17.1`
- matplotlib: `3.10.8`
- cvxpy: `not installed`
