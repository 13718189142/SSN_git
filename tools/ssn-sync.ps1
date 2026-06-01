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

function Assert-LastExit {
    param([string]$Name)
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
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
import sys
sys.path.insert(0, str(Path.cwd()))
from full_exp_line.tests import run_all_tests
out = Path("full_exp_line/_tmp_git_smoke_local")
df = run_all_tests(out)
passed = int(df.passed.sum())
total = len(df)
print(passed, "/", total)
failed = df[~df.passed]
if len(failed):
    print(failed.to_string(index=False))
raise SystemExit(0 if passed == total else 1)
'@
            $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("ssn_local_smoke_{0}.py" -f ([guid]::NewGuid().ToString("N")))
            Set-Content -LiteralPath $tmp -Value $code -Encoding UTF8
            Push-Location $PackageRoot
            try {
                & $Python -B $tmp
                Assert-LastExit "Local correctness tests"
            } finally {
                Pop-Location
                Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
            }
        }
    }

    Invoke-Step "Stage local changes" {
        git add -A
        Assert-LastExit "git add"
        $status = git status --porcelain
        Assert-LastExit "git status"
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
            Assert-LastExit "git commit"
        }
    } elseif ($hasChanges -and $NoCommit) {
        Write-Host "Leaving staged changes uncommitted because -NoCommit was supplied."
    }

    if (-not [bool](git status --porcelain)) {
        Invoke-Step "Push to server remote" {
            git push
            Assert-LastExit "git push"
        }

        Invoke-Step "Update server clone" {
            $pullCmd = "cd $ServerRepo && git pull --ff-only && git rev-parse --short HEAD"
            ssh $SshHost $pullCmd
            Assert-LastExit "server git pull"
        }

        if (-not $SkipServerTests) {
            Invoke-Step "Run server correctness tests" {
                $serverCode = @'
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from full_exp_line.tests import run_all_tests
out = Path("full_exp_line/_tmp_git_smoke")
df = run_all_tests(out)
passed = int(df.passed.sum())
total = len(df)
print(passed, "/", total)
failed = df[~df.passed]
if len(failed):
    print(failed.to_string(index=False))
raise SystemExit(0 if passed == total else 1)
'@
                $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("ssn_server_smoke_{0}.py" -f ([guid]::NewGuid().ToString("N")))
                Set-Content -LiteralPath $tmp -Value $serverCode -Encoding UTF8
                try {
                    scp -q $tmp "$SshHost`:/tmp/ssn_server_smoke.py"
                    Assert-LastExit "copy server smoke test"
                    $serverTest = "cd $ServerParent && $ServerPython -B /tmp/ssn_server_smoke.py"
                    ssh $SshHost $serverTest
                    Assert-LastExit "Server correctness tests"
                } finally {
                    Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
                    ssh $SshHost "rm -f /tmp/ssn_server_smoke.py" | Out-Null
                }
            }
        }

        if (-not [string]::IsNullOrWhiteSpace($RunStressScenario)) {
            Invoke-Step "Run server stress scenario: $RunStressScenario" {
                $runCmd = "cd $ServerParent && $ServerPython -B full_exp_line/run_stress_case_try_20260531.py --scenario $RunStressScenario"
                ssh $SshHost $runCmd
                Assert-LastExit "server stress scenario"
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
                Assert-LastExit "fetch stress results"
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
