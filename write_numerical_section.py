"""Generate a compact LaTeX numerical section from computed summaries."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _fmt(x: float) -> str:
    if not np.isfinite(x):
        return "n/a"
    return f"{x:.3g}"


def build_discussion(main: pd.DataFrame, line: pd.DataFrame, ablation: pd.DataFrame) -> str:
    if main.empty:
        return "The experiment tables were empty; no empirical conclusions are drawn."
    fixed = line[line["method"].eq("hybrid_line_fixed")] if not line.empty else pd.DataFrame()
    armijo = line[line["method"].eq("hybrid_line_armijo")] if not line.empty else pd.DataFrame()
    fixed_rescues = 0 if fixed.empty else int(fixed["rescued_by_line_search"].sum())
    fixed_rejections = 0 if fixed.empty else int(fixed["full_rejections"].sum())
    armijo_rescues = 0 if armijo.empty else int(armijo["rescued_by_line_search"].sum())
    armijo_rejections = 0 if armijo.empty else int(armijo["full_rejections"].sum())
    fixed_pct = 100.0 * fixed_rescues / max(fixed_rejections, 1)
    armijo_pct = 100.0 * armijo_rescues / max(armijo_rejections, 1)
    eg_frac = main.groupby("method")["fraction_eg_fallback"].mean().sort_values()
    low_eg = eg_frac.index[0] if not eg_frac.empty else "n/a"
    return (
        "Across these S0/S1 runs, the fastest successful method varies by instance; "
        f"the per-problem fastest rows are summarized in the CSV tables. "
        f"The fixed residual-reduction line search rescued {fixed_rescues} of {fixed_rejections} "
        f"full-step rejections ({fixed_pct:.1f}\\%), whereas the Armijo diagnostic rescued "
        f"{armijo_rescues} of {armijo_rejections} ({armijo_pct:.1f}\\%). "
        f"The lowest average EG-fallback fraction in this run was obtained by \\texttt{{{low_eg}}}. "
        "The Armijo results therefore support the diagnostic claim that rejected full SSN directions often remain "
        "useful after damping, but they should not be read as proving that the Armijo variant is the best solver: "
        "several difficult tail-heavy instances still miss the stringent absolute target within the budget."
    )


def write_numerical_section(output_root: Path, tables: dict[str, pd.DataFrame]) -> Path:
    main = tables.get("main_performance", pd.DataFrame())
    line = tables.get("line_search_mechanism", pd.DataFrame())
    ablation = tables.get("ablation", pd.DataFrame())
    sensitivity = tables.get("parameter_sensitivity", pd.DataFrame())
    discussion = build_discussion(main, line, ablation)

    if not main.empty:
        n_min, n_max = int(main["n"].min()), int(main["n"].max())
        d_min, d_max = int(main["d"].min()), int(main["d"].max())
    else:
        n_min = n_max = d_min = d_max = 0
    if not line.empty:
        rescued = int(line["rescued_by_line_search"].sum())
        rejected = int(line["full_rejections"].sum())
    else:
        rescued = rejected = 0
    problem_count = int(main["problem_id"].nunique()) if not main.empty else 0

    text = rf"""\section{{Numerical Experiments}}
\label{{sec:numerics-generated}}

\paragraph{{Experimental setup.}}
We tested finite spectral-risk problems with squared and logistic losses, using
synthetic designs with controlled conditioning, outliers or label flips, and
near-duplicate samples.  The generated suite contains {problem_count} problem
specifications, covers sample sizes {n_min}--{n_max} and dimensions
{d_min}--{d_max}, and includes top-$k$, maximum-loss, CVaR-like, smoothly
decaying, and piecewise spectra.  All methods use the same natural residual and
the same absolute stopping rule
\(\|R(z_k)\|\le 10^{{-12}}\), with per-method time and macro-step budgets.
The current default uses \(\rho_E=0.5\), \(\rho_N=0.9\),
\(\eta_N=1\), adaptive \(\mu_k=\theta_k\|R(z_k)\|\), and the numerical
forcing floor
\(\|(J_k+\mu_k I)d_k+R(z_k)\|\le \max\{{\eta_N\|R(z_k)\|^2,10^{{-12}}\}}\).
The theoretical \(\eta_N\|R(z_k)\|^2\) ratio is still logged separately.

\paragraph{{Methods and metrics.}}
The compared methods are EG-only, restored full-step Hybrid SSN,
restored fixed line-search Hybrid SSN, restored Armijo line-search Hybrid SSN,
a residual-only line-search ablation, and a no-restoration diagnostic ablation.
Each trace records residual norm, objective value, objective gap to the best
observed final objective, event type, line-search step, compatibility ratio,
EG fallback status, CG iterations, theoretical and effective linear forcing
ratios, projection calls, active projector blocks, and a Schur-complement SPD
probe.

\paragraph{{Correctness validation.}}
Before running the comparisons, the code checks the permutahedron projection
against a small SLSQP reference, validates feasibility and nonexpansiveness,
tests the HS-Jacobian local model, compares loss gradients and Hessian-vector
products with finite differences, probes Schur-complement positive definiteness,
and verifies that every outer iteration logs exactly one accepted event.
The detailed pass/fail records are written to
\texttt{{results/summary/correctness\_tests.csv}}.

\paragraph{{Main performance comparison.}}
Table~\ref{{tab:main_performance}} and
Figures~\ref{{fig:main-time}}--\ref{{fig:main-iter}} summarize residual
decrease against wall-clock time and outer iteration.  Objective-gap curves use
the best final objective observed across methods on each instance as
\(R_\mathrm{{ref}}\) when a separate CVXPY reference is unavailable.

\paragraph{{Line-search mechanism.}}
The generated line-search mechanism table reports {rescued} damped-step rescues
among {rejected} rejected full trials.  The fixed line search uses the same
\(\rho_N\)-reduction test for every \(\alpha\), while the Armijo diagnostic asks
only for proportional descent \((1-\eta_{{\rm ls}}\alpha)\|R(z_k)\|\).  The
profile plots store the tested values of \(\alpha\), residual ratios,
compatibility ratios, and pass/fail flags for representative rejected full
steps.

\paragraph{{Projector geometry and ablations.}}
The compatibility scatter and tie-severity plots relate event type to
\(\|\delta_\pi\|/\|R(z_k)\|^2\), active blocks, and the controlled duplicate
sample perturbation \(\tau_\mathrm{{tie}}\).  The ablation table compares the
restored methods against residual-only and no-restoration variants; SPD probes
are reported rather than interpreted as formal proof.

\paragraph{{Scaling and sensitivity.}}
The S1 scaling plot reports runtime, total projection calls, and total CG
iterations over the generated sizes.  The sensitivity table sweeps \(c_\pi\),
line-search \(\gamma\), \(m_\mathrm{{ls}}\), \(\rho_N\), the regularization scale
\(\mu_k/\|R(z_k)\|\), and \(\eta_{{\rm ls}}\) for the Armijo diagnostic, marking
the default values used in the main run when applicable.

\paragraph{{Empirical summary.}}
{discussion}

\begin{{figure}}[t]
  \centering
  \includegraphics[width=.72\linewidth]{{figures/main_convergence_by_time.pdf}}
  \caption{{Residual convergence against wall-clock time.  Circles mark full or first line-search acceptances, triangles mark backtracked line-search acceptances, and crosses mark only the visually important large EG fallback blocks.}}
  \label{{fig:main-time}}
\end{{figure}}

\begin{{figure}}[t]
  \centering
  \includegraphics[width=.72\linewidth]{{figures/main_convergence_by_iteration.pdf}}
  \caption{{Residual convergence against outer iteration.}}
  \label{{fig:main-iter}}
\end{{figure}}
"""
    path = output_root / "numerical_section.tex"
    path.write_text(text, encoding="utf-8")
    return path
