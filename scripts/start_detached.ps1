# Launch run_all.ps1 as its own hidden Windows process, so training keeps going
# after the terminal (or the Claude session) that started it closes.
# Progress: outputs\run_all.log   Stop: Stop-Process -Id (Get-Content outputs\run_all.pid)
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Overrides)

$root = Split-Path -Parent $PSScriptRoot
$overrideText = ($Overrides | ForEach-Object { "'$_'" }) -join " "
$command = "Set-Location '$root'; `$env:PATH = '$root\.venv\Scripts;' + `$env:PATH; " +
           "`$env:PYTHONWARNINGS = 'ignore'; " +
           "& '$root\scripts\run_all.ps1' $overrideText *>&1 | Out-File -Append -Encoding utf8 '$root\outputs\run_all.log'"
New-Item -ItemType Directory -Force "$root\outputs" | Out-Null
$proc = Start-Process powershell -WindowStyle Hidden -PassThru `
    -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $command)
$proc.Id | Out-File -Encoding ascii "$root\outputs\run_all.pid"
Write-Output "Started run_all (PID $($proc.Id)); log: $root\outputs\run_all.log"
