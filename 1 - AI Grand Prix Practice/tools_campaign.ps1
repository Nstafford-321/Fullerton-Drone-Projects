# Full-race test campaign for AI Grand Prix Practice (headless, one Webots at a time).
# Runs whole races back to back the way a user does - skill memory carried over between races unless -Fresh,
# rendering on unless -NoRender - and prints one line per race: laps valid, contacts, how it ended.
# Example: .\tools_campaign.ps1 -Project "<copy of the project>" -Runs 5 -Seed 7 -Tag gui
param([string]$Project = "C:\Users\nicho\Projects\AI Grand Prix Practice", [int]$Runs = 3, [int[]]$Seeds = @(7),
      [int]$Laps = 10, [string]$Tag = "camp", [switch]$Fresh, [switch]$NoRender, [int]$Timeout = 1200,
      [string]$Out = (Join-Path $PSScriptRoot "runs"))
New-Item -ItemType Directory -Force $Out | Out-Null
$w = "C:\Program Files\Webots\msys64\mingw64\bin\webotsw.exe"
$world = Join-Path $Project "worlds\ai_grand_prix_practice.wbt"
$env:RACE_AUTOQUIT = "1"; $env:RACE_LAPS = "$Laps"
if ($Fresh) { $env:RACE_FRESH = "1" } else { Remove-Item Env:RACE_FRESH -ErrorAction SilentlyContinue }
foreach ($seed in $Seeds) {
    for ($r = 1; $r -le $Runs; $r++) {
        $env:RACE_SEED = "$seed"
        $log = "$Out\$Tag-s$seed-r$r.txt"
        $wargs = @('--batch', '--mode=fast', '--stdout', '--stderr', '--minimize')
        if ($NoRender) { $wargs += '--no-rendering' }
        $p = Start-Process -FilePath $w -ArgumentList ($wargs + "`"$world`"") -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru
        $timedOut = -not $p.WaitForExit($Timeout * 1000)
        if ($timedOut) { Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'ai_grand_prix' -and $_.CommandLine -match '--batch' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force } }
        $t = @(Get-Content $log)
        $lapLines = @($t | Select-String '\] LAP \d+ complete')
        $valid = @($lapLines | Where-Object { $_.Line -notmatch 'INVALID' }).Count
        $contacts = @($t | Select-String 'Contact!').Count
        $end = if ($t | Select-String 'Landed. Motors disarmed') { "landed" } else { "" }
        $crash = $t | Select-String '\] CRASH|FAILSAFE|giving up|Traceback' | Select-Object -First 1
        $skill = ($t | Select-String 'SKILL MEMORY: run' | Select-Object -First 1)
        $start = if ($skill) { ($skill.Line -replace '.*racing starts at (\d+) mph.*', 'start $1 mph') } else { "start fresh" }
        $best = ($lapLines | ForEach-Object { [double]($_.Line -replace '.*complete: ([\d.]+) s.*', '$1') } | Measure-Object -Minimum).Minimum
        "{0} seed {1} run {2}: laps {3}/{4} valid  contacts {5}  best {6:N2} s  {7}  {8} {9}{10}" -f $Tag, $seed, $r, $valid, $lapLines.Count, $contacts, $best, $start, $end,
            $(if ($crash) { "| " + $crash.Line.Trim() } else { "" }), $(if ($timedOut) { " TIMEOUT" } else { "" })
    }
}
