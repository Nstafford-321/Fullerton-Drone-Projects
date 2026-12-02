# Headless test run (no window).
#   .\run_headless.ps1 -Seed 7 -Laps 3 [-Trace] [-Test fc]                    gate racing (FPV)
#   .\run_headless.ps1 -World air65_groundcam.wbt -Mission box [-Seed 7]     ground-camera mode
# Log: logs\headless_<world>_<seed>.txt
# Author: Nicholas Stafford, built with Claude Code
param(
    [string]$Test = "",
    [int]$Seed = 7,
    [int]$Laps = 3,
    [int]$Timeout = 240,
    [switch]$Trace,
    [string]$World = "air65_practice.wbt",
    [string]$Mission = "",
    [string]$Out = ""
)
$root = Split-Path $PSScriptRoot -Parent
$worldPath = Join-Path $root ("worlds\" + $World)
$webots = "C:\Program Files\Webots\msys64\mingw64\bin\webots.exe"
if (-not $Out) { $Out = Join-Path $root ("logs\headless_" + [IO.Path]::GetFileNameWithoutExtension($World) + "_$Seed$Test.txt") }
$job = Start-Job -ScriptBlock {
    param($webots, $world, $test, $seed, $laps, $trace, $mission)
    $env:AIR65_AUTOQUIT = "1"
    $env:AIR65_SEED = "$seed"
    $env:AIR65_LAPS = "$laps"
    if ($test) { $env:AIR65_TEST = $test }
    if ($trace) { $env:AIR65_TRACE = "1" }
    if ($mission) { $env:AIR65_MISSION = $mission }
    & $webots --batch --mode=fast --no-rendering --stdout --stderr --minimize $world 2>&1
} -ArgumentList $webots, $worldPath, $Test, $Seed, $Laps, $Trace.IsPresent, $Mission
$done = Wait-Job $job -Timeout $Timeout
$text = Receive-Job $job | Out-String
if (-not $done) {
    Write-Output "TIMEOUT after $Timeout s - stopping Webots job"
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'air65_' -and $_.CommandLine -match '--batch' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    Stop-Job $job
}
Remove-Job $job -Force
$text | Out-File -Encoding utf8 $Out
Write-Output "log: $Out"
