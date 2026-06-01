param(
    [string]$Message = "",
    [string]$Python = "C:\Users\13781\AppData\Local\Python\pythoncore-3.14-64\python.exe",
    [string]$SshHost = "ssn-python-server",
    [string]$ServerRepo = "/root/ssn_runs/full_exp_line",
    [string]$ServerParent = "/root/ssn_runs",
    [string]$ServerPython = "/root/ssn_ssh_run/venv/bin/python",
    [switch]$SkipLocalTests,
    [switch]$SkipServerTests,
    [switch]$NoCommit,
    [string]$RunStressScenario = "",
    [switch]$FetchStressResults
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PackageRoot = Resolve-Path (Join-Path $RepoRoot "..")

function Invoke-Step {
    param(
        [string]$Name,
        [scriptblock]$Body
    )
    Write-Host ""
    Write-Host "==> $Name"
    & $Body
}

function Assert-Program {
    param([string]$Program)
    if (-not (Get-Command $Program -ErrorAction SilentlyContinue)) {
        throw "Required program not found: $Program"
    }
}

Assert-Program "git"
Assert-Program "ssh"

Push-Location $RepoRoot
try {
    $initialHead = (git rev-parse --short HEAD).Trim()
    Write-Host "Local repo: $RepoRoot"
    Write-Host "Starting commit: $initialHead"

    if (-not $SkipLocalTests) {
        Invoke-Step "Run local correctness tests" {
            if (-not (Test-Path -LiteralPath $Python)) {
                throw "Python not found: $Python"
            }
            $code = @'
from pathlib import Path
from full_exp_line.tests import run_all_tests
out = Path("full_exp_line/_tmp_git_smoke_local")
df = run_all_tests(out)
passed = int(df.passed.sum())
total = len(df)
print(f"{passed} / {total}")
failed = df[~df.passed]
if len(failed):
    print(failed.to_string(index=False))
raise SystemExit(0 if passed == total else 1)
'@
            Push-Location $PackageRoot
            try {
                & $Python -B -c $code
            } finally {
                Pop-Location
            }
        }
    }

    Invoke-Step "Stage local changes" {
        git add -A
        $status = git status --porcelain
        if ($status) {
            Write-Host $status
        } else {
            Write-Host "No local changes to commit."
        }
    }

    $hasChanges = [bool](git status --porcelain)
    if ($hasChanges -and -not $NoCommit) {
        if ([string]::IsNullOrWhiteSpace($Message)) {
            throw "Local changes exist. Re-run with -Message `"short commit message`" or use -NoCommit."
        }
        Invoke-Step "Commit local changes" {
            git commit -m $Message
        }
    } elseif ($hasChanges -and $NoCommit) {
        Write-Host "Leaving staged changes uncommitted because -NoCommit was supplied."
    }

    if (-not [bool](git status --porcelain)) {
        Invoke-Step "Push to server remote" {
            git push
        }

        Invoke-Step "Update server clone" {
            $pullCmd = "cd $ServerRepo && git pull --ff-only && git rev-parse --short HEAD"
            ssh $SshHost $pullCmd
        }

        if (-not $SkipServerTests) {
            Invoke-Step "Run server correctness tests" {
                $serverTest = @"
cd $ServerParent && $ServerPython -B - <<'PY'
from pathlib import Path
from full_exp_line.tests import run_all_tests
out = Path("full_exp_line/_tmp_git_smoke")
df = run_all_tests(out)
passed = int(df.passed.sum())
total = len(df)
print(f"{passed} / {total}")
failed = df[~df.passed]
if len(failed):
    print(failed.to_string(index=False))
raise SystemExit(0 if passed == total else 1)
PY
"@
                ssh $SshHost $serverTest
            }
        }

        if (-not [string]::IsNullOrWhiteSpace($RunStressScenario)) {
            Invoke-Step "Run server stress scenario: $RunStressScenario" {
                $runCmd = "cd $ServerParent && $ServerPython -B full_exp_line/run_stress_case_try_20260531.py --scenario $RunStressScenario"
                ssh $SshHost $runCmd
            }
        }

        if ($FetchStressResults) {
            Invoke-Step "Fetch stress results" {
                $head = (git rev-parse --short HEAD).Trim()
                $target = Join-Path $RepoRoot "stress_case_try_server_$head"
                if (Test-Path -LiteralPath $target) {
                    Remove-Item -LiteralPath $target -Recurse -Force
                }
                scp -q -r "$SshHost`:$ServerRepo/stress_case_try_20260531" $target
                Write-Host "Fetched to $target"
            }
        }
    } else {
        Write-Host "Skipping push/server steps because the working tree is not clean."
    }

    Invoke-Step "Final status" {
        git status --short
        git rev-parse --short HEAD
    }
} finally {
    Pop-Location
}
