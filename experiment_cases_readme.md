# Recommended Experiment Cases

This note records the experiment cases that should be used as the default
paper-facing benchmark set, and which synthetic stress cases should be kept out
of the main table.  The goal is to make future runs easier to restart without
letting pathological examples dominate the story.

## Current Data Status

The main benchmark set in this file uses generated finite-sample losses.  The
notebook-origin `synthetic`, `ad`, and `svmguide1` cases are a separate
real/notebook-data extension documented in `realdata_cases_readme.md`.  Do not
mix that notebook triplet into the 12 synthetic cases below when reporting the
main synthetic success rate.

## Main Benchmark Set

Use these cases for the main performance table or main convergence plots.
They are synthetic, but each has a clean modeling role.

| Case | Source | Role |
|---|---|---|
| `dense_ridge_quadratic` | `run_ppa_experiments.py` | Smooth sanity check with dense spectrum and ridge. |
| `topk_quadratic` | `run_ppa_experiments.py` | Natural top-k spectral-risk test; hard but not purely pathological. |
| `cvar_quadratic` | `run_ppa_experiments.py` | Tail-risk/CVaR counterpart to top-k. |
| `rank_deficient_quadratic` | `run_ppa_experiments.py` | Degenerate design stress test, useful for robustness. |
| `s0_logistic_flip_cvar95` | `experiments.py` | Synthetic robust classification with label flips. |
| `s1_logistic_cvar99` | `experiments.py` | Harder CVaR logistic classification stress case. |
| `s1_scale_n100_d10` to `s1_scale_n1000_d20` | `experiments.py` | Scaling and timing checks, not geometry stress tests. |

Recommended default success thresholds:

- Use `1e-8` for broad algorithm screening and variant selection.
- Use `1e-12` only for final high-accuracy confirmation, with longer time and
  outer-iteration budgets.

Current default SSN+PPA comparison:

- Use `run_readme_algorithm_compare.py` with its current defaults for the
  12-case README comparison.
- These defaults implement the tuned certified SSN+PPA retry profile from the
  Friday-after-noon runs: fixed `mu=0.002`, `ppa_c=0.01`, `target_rel=0.5`,
  8 retry attempts with fixed target, robust inner phase enabled, and no forced
  multi-step PPA repair loop.
- Historical evidence: `outputs/readme_algorithm_compare_tunedppa_ssn0516bare`
  reached `12/12` for `SSN+PPA` at `tol=1e-12`.
- Do not use `outputs/readme_algorithm_compare_l5_20260703` as the default
  comparison.  That folder is a later `L=5` repair probe and is useful only for
  diagnosing repair length; its `SSN+PPA` result was much weaker.

## Mechanism Diagnostics

Use these cases to explain why compatibility, restoration, and fallback design
matter.  They should be plotted or summarized separately from the main table.

| Case | Why keep it |
|---|---|
| `s1_tie_tau_1em06`, `s1_tie_tau_0p0001`, `s1_tie_tau_0p01` | Controlled near-tie sweep for compatibility and active-face behavior. |
| `s1_neartie_seed71` | Representative hard near-tie seed. |
| `s1_squared_maxloss` | Max-loss style active-face stress, useful for diagnostics. |
| `s1_squared_piecewise` | Piecewise spectrum stress without being as extreme as max-loss only. |

For mechanism plots, prefer local-regime diagnostics: only include iterations
where the residual is already small enough and the relevant SSN/PPA step was
actually attempted or accepted.

## Move Out Of Main Experiments

These cases are still useful, but they should not anchor the headline success
rate.

| Case | Recommendation | Reason |
|---|---|---|
| `tie_boundary_quadratic` | Appendix/failure diagnostic only. | Combines top-k 5%, near-exact ties, outliers, and high condition number. |
| `s1_restoration_stress_maxloss` | Restoration diagnostic only. | `kappa=1e4`, max-loss, tiny/no ridge; too adversarial for a main benchmark. |
| `s1_squared_top01` | Appendix only. | Top 1% with modest `n` is almost max-loss and has weak statistical representativeness. |
| `s1_neartie_seed72`, `s1_neartie_seed73` | Hard-case diagnostics only. | Useful microscopes for failure modes, not representative cases. |
| `tau=0` and `tau=1e-10` tie sweeps | Use at most one in main text. | They are near-degenerate active-face boundary tests. |

## Suggested Future Runs

1. Main synthetic screening at `tol=1e-8`:
   `dense_ridge_quadratic`, `topk_quadratic`, `cvar_quadratic`,
   `rank_deficient_quadratic`, and the logistic CVaR cases.
2. High-accuracy confirmation at `tol=1e-12` on the same main set, with longer
   budgets.
3. Tie-sweep mechanism plot using moderate `tau` values, not every degenerate
   edge case.
4. Separate real/notebook-data extension using the canonical cases in
   `realdata_cases_readme.md`.
