# Full experiment: train, evaluate and explain all three models, then compare.
# Run from the project root with the venv active:  .\scripts\run_all.ps1
# Extra config overrides are passed through, e.g.:  .\scripts\run_all.ps1 data.max_train_samples=20000
#
# Safe to re-run after an interruption: each model's latest run is resumed from
# last.pt, and finished steps (training, evaluation, figures) are skipped.
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Overrides)

# "Continue", not "Stop": Windows PowerShell 5.1 turns any stderr line from python
# (warnings, tqdm progress bars) into a terminating error under "Stop". Failures are
# caught through $LASTEXITCODE instead.
$ErrorActionPreference = "Continue"
$env:HF_HUB_DISABLE_PROGRESS_BARS = "1"

function Invoke-Step([string]$What, [string[]]$PyArgs) {
    Write-Output "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $What"
    python @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit $LASTEXITCODE)" }
}

$runs = @()
foreach ($model in @("resnet50", "vit_b16", "hybrid")) {
    $runDir = Get-ChildItem "outputs/runs" -Directory -Filter "${model}_*" -ErrorAction SilentlyContinue |
        Sort-Object Name | Select-Object -Last 1 -ExpandProperty FullName

    if ($runDir -and (Test-Path "$runDir/train_summary.json")) {
        Write-Output "=== $model already trained: $runDir"
    } elseif ($runDir -and (Test-Path "$runDir/last.pt")) {
        Invoke-Step "resume $model" @("scripts/train.py", "--resume", $runDir)
    } else {
        $trainArgs = @("scripts/train.py", "--config", "configs/$model.yaml")
        if ($Overrides) { $trainArgs += @("--set") + $Overrides }
        Invoke-Step "train $model" $trainArgs
        $runDir = Get-ChildItem "outputs/runs" -Directory -Filter "${model}_*" |
            Sort-Object Name | Select-Object -Last 1 -ExpandProperty FullName
    }

    if (-not (Test-Path "$runDir/eval/results.csv")) {
        Invoke-Step "evaluate $model" @("scripts/evaluate.py", "--checkpoint", "$runDir/best.pt")
    }
    if (-not (Test-Path "$runDir/explain/explain_test.png")) {
        Invoke-Step "explain $model (test)" @("scripts/explain.py", "--checkpoint", "$runDir/best.pt")
    }
    if ((Test-Path "data/processed/dfdc/manifest.csv") -and -not (Test-Path "$runDir/explain/explain_dfdc.png")) {
        Invoke-Step "explain $model (dfdc)" @("scripts/explain.py", "--checkpoint", "$runDir/best.pt",
            "--manifest", "data/processed/dfdc/manifest.csv")
    }
    $runs += $runDir
}
Invoke-Step "compare runs" (@("scripts/compare_runs.py") + $runs + @("--out", "outputs/comparison"))
Write-Output "=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ALL DONE"
