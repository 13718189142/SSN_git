# PPA Fallback Variants

This note records the two PPA fallback variants that are worth keeping for
future experiments.  The purpose is to separate the clean theoretical baseline
from the more practical retry implementation.

## Variant 1: Simple Certified PPA

This is the clean baseline.  Use it when the paper needs a minimal PPA fallback
with a readable convergence story.

State update:

```text
try restored SSN
if SSN is accepted:
    continue
else:
    solve one certified PPA subproblem
    accept only if the certificate passes
```

Certificate:

```text
||G_k|| <= min(c_ppa * mu_k^-2, theta_r * r_k, eps_j)
eps_j = eps0 / (j + 1)^(1 + delta)
```

Recommended practical parameters:

| Parameter | Value |
|---|---|
| `ppa_beta` | `0.0` |
| `ppa_kappa1` | `0.02` |
| `ppa_target_rel` | `0.1` |
| `ppa_target_summable_eps0` | `1.0` |
| `ppa_target_summable_delta` | `0.1` |
| `ppa_reject_failed_certificate` | `True` |

This variant is simple, fast, and easy to explain.  It should be the first PPA
baseline in any table.

## Variant 2: Fixed-Target Certified PPA Retry

This is the default practical SSN+PPA version.  Use it when the goal is high
reliability under fixed time budgets.

State update:

```text
try restored SSN
if SSN is accepted:
    continue

ppa_count += 1
mu_base = ppa_mu_schedule(ppa_count)
target = min(theta_r * r_k, eps0 / (ppa_count + 1)^(1 + delta), c_ppa * mu_base^-2)
target_practical = max(target, inner_abs_floor)

mu_try = mu_base
inner_budget = base_inner_budget
for retry in 0..max_retry:
    solve the PPA subproblem with mu_try and inner_budget
    if ||G_k|| <= target_practical:
        accept the PPA state
        break
    optionally run a robust L-BFGS-B inner phase
    inner_budget *= inner_growth
    mu_try *= gamma_mu

if no certified point is found:
    report PPA_INNER_FAIL / FAIL
```

The key design choice is that the certificate target is fixed by `mu_base`.
Retry may increase `mu_try` to make the inner problem easier, but retry must not
make the certificate itself stricter.

Recommended practical parameters:

| Parameter | Value |
|---|---|
| `ppa_beta` | `0.0` |
| `ppa_kappa1` | `0.002` |
| `ppa_c` | `0.01` |
| `ppa_target_rel` | `0.5` |
| `ppa_target_quad` | `None` |
| `ppa_target_summable_eps0` | `1.0` |
| `ppa_target_summable_delta` | `0.1` |
| `ppa_mu_use_fallback_count` | `True` |
| `ppa_retry_max_attempts` | `8` |
| `ppa_retry_gamma_mu` | `2.0` |
| `ppa_retry_inner_growth` | `2.0` |
| `ppa_retry_fixed_target` | `True` |
| `ppa_inner_abs_floor` | `1e-12` |
| `ppa_retry_robust_phase` | `True` |
| `ppa_robust_maxiter` | `200` |
| `ppa_retry_exhausted_to_eg` | `False` |
| `ppa_repair_steps` | `0` by default |
| `max_outer` | `1000000` for the 12-case README comparison |

Do not use a hard `10 r_k^2` PPA target in the main retry variant.  That
quadratic forcing is natural for local SSN steps, but it is too strict for PPA
as a global repair step.

Evidence for this default:

- `outputs/readme_algorithm_compare_tunedppa_ssn0516bare`: `SSN+PPA` reached
  `12/12` on the 12 README main cases at `tol=1e-12`.
- `outputs/readme_algorithm_compare_l5_20260703`: the later `L=5` repair probe
  is useful diagnostically but should not be used as the default, because its
  `SSN+PPA` result was only `4/12`.
- `outputs/ppa_mu_scaled_readme_20260704`: `clip c=100`, `switch 1e-2`, and
  `switch 1e-6` also reached `12/12` for hybrid SSN+PPA.  Treat these as
  optional mu-scaling/tail profiles rather than the default comparison setting.

## Envelope Option

A weak residual envelope can be enabled for theorem-friendly global residual
statements:

```text
r_{k+1} <= (1 + xi_k) * max_recent_residual + eps_k
xi_k = xi0 / (k + 1)^(1 + delta)
eps_k = eps0 / (k + 1)^(1 + delta)
```

Use a wide envelope for experiments.  In the latest fixed-target retry runs,
the envelope and no-envelope variants gave identical success counts, which
means the envelope was not driving the numerical behavior.

## Current Interpretation

- Simple certified PPA is the paper-clean baseline.
- Fixed-target certified PPA retry is the practical best variant.
- `cert-only` and `cert + envelope` should both be reported only when the
  theorem discussion needs the envelope; otherwise keep the table compact.
- Extremely hard top-k and near-tie failures should be analyzed separately as
  geometry/certificate failures, not as the main performance story.
