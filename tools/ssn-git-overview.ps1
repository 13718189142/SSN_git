param(
    [switch]$Detailed
)

$ErrorActionPreference = "Stop"

function Show-Section {
    param([string]$Title)
    Write-Host ""
    Write-Host "== $Title =="
}

function Show-Git {
    param(
        [string[]]$GitArgs
    )
    & git @GitArgs
    if ($LASTEXITCODE -ne 0) {
        throw "git $($GitArgs -join ' ') failed with exit code $LASTEXITCODE"
    }
}

Show-Section "Repository"
Show-Git -GitArgs @("rev-parse", "--show-toplevel")
Show-Git -GitArgs @("status", "--short", "--branch")

Show-Section "Tracked diff summary"
Show-Git -GitArgs @("diff", "--stat")

Show-Section "Untracked files by size"
$untracked = & git ls-files --others --exclude-standard
if ($LASTEXITCODE -ne 0) {
    throw "git ls-files failed with exit code $LASTEXITCODE"
}

if (-not $untracked) {
    Write-Host "No visible untracked files."
} else {
    $untracked |
        ForEach-Object {
            $item = Get-Item -LiteralPath $_ -ErrorAction SilentlyContinue
            if ($item -and -not $item.PSIsContainer) {
                [PSCustomObject]@{
                    Path = $_
                    KB = [math]::Round($item.Length / 1KB, 1)
                }
            }
        } |
        Sort-Object KB -Descending |
        Select-Object -First 30 |
        Format-Table -AutoSize
}

Show-Section "Suggested staging groups"
Write-Host "Repo hygiene:"
Write-Host "  git add .gitignore AGENTS.md tools/ssn-git-overview.ps1"
Write-Host "Core algorithm:"
Write-Host "  git add algorithms.py losses.py spectral.py experiments.py tests.py"
Write-Host "Candidate selection:"
Write-Host "  git add candidate_selection_experiments/keep_server_75pct.py candidate_selection_experiments/run_stress_candidate_selection.py"
Write-Host "Experiment drivers:"
Write-Host "  git add <selected run_*.py / audit_*.py / plot_*.py files>"

Show-Section "Remote repositories"
Show-Git -GitArgs @("remote", "-v")

Show-Section "Ignored archive sanity check"
& git check-ignore -v -- "full_exp_line_ssn_compat_20260619.tgz"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Archive is not ignored or is absent."
}

if ($Detailed) {
    Show-Section "Full diff names"
    Show-Git -GitArgs @("diff", "--name-status")
}
