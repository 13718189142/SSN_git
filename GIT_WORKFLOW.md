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
