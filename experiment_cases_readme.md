# Recommended Experiment Cases

This note records the experiment cases that should be used as the default
paper-facing benchmark set, and which synthetic stress cases should be kept out
of the main table.  The goal is to make future runs easier to restart without
letting pathological examples dominate the story.

## Current Data Status

The current `full_exp_line` Python runners use generated finite-sample losses.
There is no real-data loader in this worktree at the moment: no libsvm,
OpenML, CSV, or svmlight data path is wired into `experiments.py` or
`run_ppa_experiments.py`.

Earlier notebook-side datasets such as `ad` and `svmguide1` belong to the
ADMM/SSN_0516 workflow and should be treated as a separate real-data extension
unless they are explicitly ported into this runner.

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
4. Separate real-data extension after porting `ad`, `svmguide1`, or similar
   datasets into a clean loader for this runner.

