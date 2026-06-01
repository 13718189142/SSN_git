# Candidate Selection Experiments

This folder contains sidecar experiments for the hard case
`s1_restoration_stress_maxloss`.

The code here intentionally does not modify the main `algorithms.py` or
`projection.py` files.  It imports the current implementation and tests
alternative acceptance policies around the existing candidate generator.

Implemented trial ideas:

- evaluate a small budget of HS-Jacobian candidates before accepting;
- choose the accepted trial with the smallest restored residual;
- reject weak SSN trials when EG fallback is expected to produce a stronger
  residual reduction;
- record the residual split `||R1||_2` and `||R2||_2`;
- optionally apply a max-loss active-face dual correction.

Example:

```powershell
& "C:\Users\13781\AppData\Local\Python\pythoncore-3.14-64\python.exe" -B .\candidate_selection_experiments\run_stress_candidate_selection.py --scenario best_pool16_useful090
```

Longer runs should be launched on the SSH server:

```powershell
.\tools\ssn-server-candidates.ps1 -TimeLimit 3600 -MaxOuter 6000
```
