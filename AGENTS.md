# Repository Guidance for Codex

## Shell

- Use PowerShell commands directly in this repository.
- Do not prefix shell commands with `rtk`.

## Git Workflow

- Start every non-trivial task with `git status --short --branch`.
- Inspect content before staging with `git diff -- <path>` for tracked files.
- Avoid `git add .` unless the user explicitly asks for a broad commit.
- Prefer topic-scoped staging, for example:
  - repo hygiene: `.gitignore`, `AGENTS.md`, `tools/*.ps1`
  - core algorithm: `algorithms.py`, `losses.py`, `spectral.py`, `experiments.py`, `tests.py`
  - experiment drivers: selected `run_*.py`, `audit_*.py`, `plot_*.py`
  - reports/manifests: selected `.md` and checksum files
- Do not commit or push unless the user explicitly asks.
- If committing is requested, make small commits with clear messages and show the staged files first.

## Artifact Hygiene

- Keep generated outputs, caches, archives, PDFs, large data files, and local runtime state out of Git.
- Update `.gitignore` when a generated artifact type repeatedly appears in `git status`.
- Treat `.tgz`, `.tar.gz`, `.zip`, `.npz`, `outputs/`, `results/`, `figures/`, and caches as local artifacts unless the user says otherwise.
- `.codex/environments/` is Codex-generated local environment state and should not be committed.

## Quick Commands

- Repository overview: `powershell -ExecutionPolicy Bypass -File tools/ssn-git-overview.ps1`
- Short status only: `git status --short --branch`
- Show tracked diff summary: `git diff --stat`
- Show ignored archive check: `git check-ignore -v -- full_exp_line_ssn_compat_20260619.tgz`
