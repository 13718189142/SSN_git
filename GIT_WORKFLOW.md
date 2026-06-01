# Git Workflow

This directory is the canonical code workspace for `full_exp_line`.

Recommended usage:

1. Edit and test code locally.
2. Commit local changes.
3. Push to the SSH remote `ssn`.
4. On the server, pull or reclone the matching commit before running experiments.
5. Record the commit hash in every important experiment output directory.

Current remote layout:

- local workspace: `D:\工作附件\SSN think\SSN_0516\SSN_0516\full_exp_line`
- server bare repo: `ssn-python-server:/root/ssn_git/full_exp_line.git`
- server run clone: `ssn-python-server:/root/ssn_runs/full_exp_line`

The server should be treated as a run environment, not a second hand-edited
source tree. If a change is made during remote debugging, bring it back here,
commit it, and push again.

## One-command sync

For ordinary local edits, run this from `full_exp_line`:

```powershell
.\tools\ssn-sync.ps1 -Message "Describe the local change"
```

That command runs local correctness tests, commits tracked/untracked source
changes, pushes to the `ssn` remote, pulls the server clone, and runs server
correctness tests.

To also run the stress-case diagnostic on the server:

```powershell
.\tools\ssn-sync.ps1 -Message "Describe the local change" -RunStressScenario current_stress_loose -FetchStressResults
```

Useful options:

- `-SkipLocalTests`: skip the local smoke test.
- `-SkipServerTests`: skip the server smoke test.
- `-NoCommit`: stage changes but do not commit or push.
