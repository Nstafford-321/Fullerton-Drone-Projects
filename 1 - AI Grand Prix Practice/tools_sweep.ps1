# Headless sweep of the AI Grand Prix race over several seeds, one Webots at a time.
param([int[]]$Seeds = @(7), [int]$Laps = 1, [string]$Tag = "run", [int]$Timeout = 200, [string]$Project = "C:\Users\nicho\Projects\AI Grand Prix Practice")
$s = Join-Path $PSScriptRoot "runs"
New-Item -ItemType Directory -Force $s | Out-Null
$w = "C:\Program Files\Webots\msys64\mingw64\bin\webotsw.exe"
$world = Join-Path $Project "worlds\ai_grand_prix_practice.wbt"
$env:RACE_AUTOQUIT = "1"; $env:RACE_FRESH = "1"; $env:RACE_LAPS = "$Laps"; Remove-Item Env:RACE_TRACE -ErrorAction SilentlyContinue
foreach ($seed in $Seeds) {
    $env:RACE_SEED = "$seed"
    $out = "$s\$Tag-$seed.txt"
    $p = Start-Process -FilePath $w -ArgumentList '--batch','--mode=fast','--no-rendering','--stdout','--stderr','--minimize',"`"$world`"" -RedirectStandardOutput $out -RedirectStandardError "$out.err" -PassThru
    $timedOut = -not $p.WaitForExit($Timeout * 1000)
    if ($timedOut) { Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'ai_grand_prix' -and $_.CommandLine -match '--batch' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force } }
    $t = @(Get-Content $out)
    $ret = ($t | Select-String 'STATE: RACE -> RETURN' | Select-Object -First 1).LineNumber
    if (-not $ret) { $ret = $t.Count }
    $race = if ($t.Count) { $t[0..($ret - 1)] } else { @() }
    $pass = ($race | Select-String 'Gate .*\(\s*\d+/17\) PASS').Count
    $miss = $race | Select-String 'Gate .*\(\s*\d+/17\) MISS' | ForEach-Object { $_.Line -replace '^\[\s*([\d.]+)s\]\s+Gate\s+(\S+( top| bottom)?).*off-center ([+-][\d.]+) m side.*', '$2@$1s($4m)' }
    $crash = ($t | Select-String '\] CRASH' | Select-Object -First 1)
    $where = if ($crash) { if ($crash.LineNumber -gt $ret) { "crash on the way home" } else { "CRASH " + ($crash.Line -replace '^\[\s*([\d.]+)s\] CRASH', '$1s') } } else { "" }
    $flags = @()
    if ($race | Select-String 'giving up') { $flags += "GAVE UP" }
    if ($t | Select-String 'RETURN -> LANDING') { $flags += "landed" }
    if ($timedOut) { $flags += "TIMEOUT" }
    $lapLines = @($race | Select-String '\] LAP \d+ complete')
    $flags += "laps ok $(@($lapLines | Where-Object { $_.Line -notmatch 'INVALID' }).Count)/$($lapLines.Count)"
    $back = @($race | Select-String 'coming back to fly it').Count
    $skip = @($race | Select-String 'SKIPPED').Count
    if ($back) { $flags += "refly x$back" }
    if ($skip) { $flags += "SKIPPED x$skip" }
    $contacts = ($t | Select-String 'Contact!').Count
    "{0,-4} gates {1,3}/{2}  contacts {3,2}  {4}  miss: {5}  {6}" -f $seed, $pass, (17 * $Laps + 1), $contacts, ($flags -join ' '), ($miss -join ', '), $where
}
