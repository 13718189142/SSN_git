# Notebook Real-Data Cases

This note records the three notebook-origin cases that should be used whenever
we say "the three real-data cases" in follow-up experiments.  They come from the
`run_SRM_SSN.ipynb` comparison thread, including the June 22 16:55 request to
compare the same algorithms on `synthetic`, `ad`, and `svmguide1`.

These cases are intentionally separate from the 12 synthetic benchmark cases in
`experiment_cases_readme.md`.  The first case has `synthetic` in its notebook
name, but it belongs to this notebook triplet because it uses the saved
notebook split and the same Superquantile-BCE setup as the two real datasets.

## Canonical Case IDs

| Case ID | Notebook name | Data source | Objective |
|---|---|---|---|
| `notebook_synthetic_superquantile_q0p5_bce_l2_0` | `synthetic` | `ADMM-for-rank-based-loss-master/srm_notebook_synthetic_seed17_split.npz` | Logistic/BCE loss, Superquantile `q=0.5`, no L2 ridge. |
| `notebook_ad_superquantile_q0p5_bce_l2_0` | `ad` | `ADMM-for-rank-based-loss-master/dataset/ad.data` | Logistic/BCE loss, Superquantile `q=0.5`, no L2 ridge. |
| `notebook_svmguide1_superquantile_q0p5_bce_l2_0` | `svmguide1` | `libsvmdata.fetch_libsvm("svmguide1")` | Logistic/BCE loss, Superquantile `q=0.5`, no L2 ridge. |

## Loader Definition

The current implementation is in `run_capr_benchmark.py`:

- `REAL_CASES` lists the three canonical case IDs.
- `build_real_cases(seed=17)` constructs the three notebook cases.
- `build_real_problem(case)` converts a case into `SpectralProblem`.

Preprocessing is part of the case definition:

- `notebook_synthetic`: load the saved split from the `.npz` file.
- `ad`: drop rows containing `?`, map `ad.` to `+1`, map `nonad.` to `-1`,
  standardize feature columns, then use a deterministic 60/40 train/test split
  with seed `17`.
- `svmguide1`: load from `libsvmdata`, densify if needed, standardize feature
  columns, binarize labels to `{-1,+1}`, then use the same seed-`17` 60/40
  train/test split.

Only the training split is used in the optimization residual.  The test split
is retained only to match the notebook data preparation convention.

The spectral weights use the repository Superquantile rule with `q=0.5`, then
are reversed into the descending `sigma` convention expected by
`SpectralProblem`.

## Recommended Calls

Run all three notebook cases on the server:

```powershell
ssh ssn-python-server "cd /root/ssn_runs/ad_ppa_mu_compare && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /root/ssn_ssh_run/venv/bin/python -B full_exp_line/run_capr_benchmark.py --output-root full_exp_line/outputs/notebook_realdata_compare --families real --tol 1e-12 --time-limit 300 --max-outer 200 --max-inner 30000 --workers 12"
```

Run only one of the three cases:

```powershell
ssh ssn-python-server "cd /root/ssn_runs/ad_ppa_mu_compare && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /root/ssn_ssh_run/venv/bin/python -B full_exp_line/run_capr_benchmark.py --output-root full_exp_line/outputs/notebook_ad_only --families real --real-case-ids notebook_ad_superquantile_q0p5_bce_l2_0 --tol 1e-12 --time-limit 300 --max-outer 200 --max-inner 30000 --workers 6"
```

Restrict algorithms with `--algorithm-keys`.  Common keys are:

| Key | Meaning |
|---|---|
| `ssn_eg` | Hybrid SSN plus EG fallback, as implemented by `hybrid_full`. |
| `ssn_ppa_inner` | Hybrid SSN plus certified PPA inner fallback. |
| `capr_direct_fixed` | CAPR model candidate only, accepted only if the true PPA certificate passes. |
| `capr_warm_fixed` | CAPR model candidate used as a warm start for certified PPA inner fallback. |
| `capr_warm_clip100` | CAPR warm-start variant with clipped `mu=O(r)` schedule. |
| `capr_warm_switch1e6` | CAPR warm-start variant with a switch threshold at `r=1e-6`. |

Example:

```powershell
ssh ssn-python-server "cd /root/ssn_runs/ad_ppa_mu_compare && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /root/ssn_ssh_run/venv/bin/python -B full_exp_line/run_capr_benchmark.py --output-root full_exp_line/outputs/notebook_realdata_ssn_ppa --families real --algorithm-keys ssn_eg,ssn_ppa_inner --tol 1e-12 --time-limit 300 --max-outer 200 --max-inner 30000 --workers 6"
```

## Expected Outputs

The runner writes:

- `results/summary/capr_benchmark_summary.csv`
- `results/summary/capr_benchmark_trace_compact.csv`
- `figures/capr_realdata_r_vs_time.png`
- `figures/capr_leaderboard.png`

Keep full raw traces on the server unless a later analysis explicitly needs
them locally.

## Caveats

- The local worktree may not contain `ADMM-for-rank-based-loss-master`; the
  server path above has been the stable place to run these cases.
- `ad` is much harder than the other two notebook cases.  PPA/CAPR inner solves
  may exceed the nominal outer time budget because the budget is only checked
  between accepted or failed outer steps.
- Do not count this notebook triplet as part of the 12 synthetic main benchmark
  set.  Report it as a separate real/notebook-data comparison.
