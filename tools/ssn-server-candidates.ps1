param(
    [string[]]$Scenarios = @(
        "best_pool16_useful090",
        "best_pool16_useful095",
        "best_pool16_dual_useful090"
    ),
    [int]$TimeLimit = 3600,
    [int]$MaxOuter = 6000,
    [int]$MaxInner = 20000,
    [string]$SshHost = "ssn-python-server",
    [string]$ServerRepo = "/root/ssn_runs/full_exp_line",
    [string]$ServerPython = "/root/ssn_ssh_run/venv/bin/python",
    [switch]$FetchResults
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")

function Assert-LastExit {
    param([string]$Name)
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
}

$head = (git -C $RepoRoot rev-parse --short HEAD).Trim()
Assert-LastExit "git rev-parse"

$remoteLines = @(
    "set -euo pipefail",
    "cd $ServerRepo",
    "git pull --ff-only",
    "mkdir -p candidate_selection_experiments/outputs/_server_logs",
    "echo LOCAL_EXPECTED_COMMIT=$head",
    "echo SERVER_COMMIT=`$(git rev-parse --short HEAD)"
)

foreach ($scenario in $Scenarios) {
    $tag = "${scenario}_server_${head}_t${TimeLimit}"
    $out = "candidate_selection_experiments/outputs/$tag"
    $remoteLines += "mkdir -p '$out'"
    $remoteLines += "nohup $ServerPython -B candidate_selection_experiments/run_stress_candidate_selection.py --scenario '$scenario' --time-limit $TimeLimit --max-outer $MaxOuter --max-inner $MaxInner --output-tag '$tag' > '$out/run.log' 2>&1 & echo `$! > '$out/pid.txt'"
    $remoteLines += "echo LAUNCHED $scenario $tag PID=`$(cat '$out/pid.txt')"
}

$remoteScript = $remoteLines -join "`n"
ssh $SshHost $remoteScript
Assert-LastExit "launch server candidate experiments"

Write-Host ""
Write-Host "Launched server jobs for commit $head."
Write-Host "Check status with:"
Write-Host "ssh $SshHost `"ps -ef | grep run_stress_candidate_selection.py | grep -v grep`""
Write-Host ""
Write-Host "Tail logs with:"
Write-Host "ssh $SshHost `"tail -f $ServerRepo/candidate_selection_experiments/outputs/<tag>/run.log`""

if ($FetchResults) {
    foreach ($scenario in $Scenarios) {
        $tag = "${scenario}_server_${head}_t${TimeLimit}"
        $localTarget = Join-Path $RepoRoot "candidate_selection_experiments\outputs\$tag"
        if (Test-Path -LiteralPath $localTarget) {
            Remove-Item -LiteralPath $localTarget -Recurse -Force
        }
        scp -q -r "$SshHost`:$ServerRepo/candidate_selection_experiments/outputs/$tag" $localTarget
        Assert-LastExit "fetch $tag"
        Write-Host "Fetched $tag"
    }
}
