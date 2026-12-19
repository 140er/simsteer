<#
.SYNOPSIS
Record the ETS2 window plus the SimSteer HUD to MP4 while SimSteer drives a fixed scenario.

.DESCRIPTION
Starts SimSteer on a temp data dir (SIMSTEER_DATA_DIR) with the virtual gamepad only,
runs tools\record_drive_video.py (engage, scenario hotkeys, disengage), and leaves
<scenario>-<sha8>-<time>.mp4 and .json next to each other in -OutDir. It opens no wheel,
applies no force feedback, and writes nothing into an ETS2 folder.

Start ETS2 first, windowed or borderless on the primary monitor, with the scenario's
save loaded. The take selects the device camera itself (-Camera cab for the cab) and
stops if the picture does not show it; use a -StateSeed calibrated on that camera.
Run -List for the scenarios. See docs\SETUP.md, "Record a drive video".

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\record_drive_video.ps1 -Scenario lane_change -StateSeed <calibrated-data-dir> -OutDir <clips-dir>
#>
param(
    [string]$Scenario,
    [string]$OutDir = (Join-Path $env:USERPROFILE 'Videos\SimSteer'),
    # A calibrated SimSteer data dir to copy into the temp dir; without it SimSteer refuses to engage.
    [string]$StateSeed,
    [string]$TempRoot = [IO.Path]::GetTempPath(),
    [string]$Python,
    [string]$Ffmpeg,
    [string]$HudRect,
    # Which ETS2 camera to record. 'device' is the fixed windscreen camera SimSteer is calibrated on
    # (key 6, from the SimSteer device mod); 'cab' is the interior camera.
    [ValidateSet('device', 'cab')][string]$Camera = 'device',
    [int]$Fps = 15,
    [switch]$AllowUnpushed,
    [switch]$List
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

if (-not $Python) {
    $Python = @('.venv\Scripts\python.exe', 'venv\Scripts\python.exe') | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $Python) { $Python = 'python' }
}
function Stop-With([string]$Message, [int]$Code = 2) { Write-Host "record_drive_video: $Message"; exit $Code }

if ($List) { & $Python -m tools.record_drive_video --list; exit $LASTEXITCODE }
if (-not $Scenario) { Stop-With '-Scenario is required (-List shows them)' }

# The clip has to show the pushed head: clean tracked files, commit on a remote branch.
$sha = (git rev-parse HEAD).Trim()
$branch = (git rev-parse --abbrev-ref HEAD).Trim()
if (git status --porcelain --untracked-files=no) { Stop-With 'tracked files have changes; commit and push first, the clip must show one head' }
$pushed = [bool](git branch -r --contains $sha 2>$null)
if (-not $pushed -and -not $AllowUnpushed) { Stop-With "head $($sha.Substring(0,8)) is not on a remote branch; push it (or -AllowUnpushed for a rehearsal)" }

$game = Get-Process eurotrucks2 -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $game) { Stop-With 'ETS2 (eurotrucks2.exe) is not running' }
$running = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match '-m simsteer' -and $_.ProcessId -ne $PID }
if ($running) { Stop-With "another SimSteer is running (pid $($running[0].ProcessId)); stop it first" }

# Folders the clip and the temp data must stay out of.
$forbid = @((Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'Euro Truck Simulator 2'))
if ($game.Path) { $forbid += (Split-Path (Split-Path (Split-Path $game.Path))) }

# Refuse before anything is created: neither the clips nor the temp data may land in an ETS2 folder.
function Test-Inside([string]$Path, [string]$Root) {
    $p = [IO.Path]::GetFullPath($Path).TrimEnd('\'); $r = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    return ($p -eq $r) -or $p.StartsWith($r + '\', [StringComparison]::OrdinalIgnoreCase)
}
foreach ($f in $forbid) {
    if (Test-Inside $OutDir $f) { Stop-With "-OutDir is inside $f; record somewhere else" }
    if (Test-Inside $TempRoot $f) { Stop-With "-TempRoot is inside $f; use another folder" }
}

$data = Join-Path $TempRoot ("simsteer-rec-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force $data | Out-Null
New-Item -ItemType Directory -Force $OutDir | Out-Null
$jsonl = Join-Path $data 'run.jsonl'
$stdout = Join-Path $data 'stdout.txt'
$simArgs = @('--game', 'ets2', '--device', 'gamepad', '--no-tuner', '--log-jsonl', $jsonl)
$code = 2
$sim = $null
try {
    if ($StateSeed) {
        if (-not (Test-Path $StateSeed)) { Stop-With "-StateSeed $StateSeed not found" }
        Copy-Item (Join-Path $StateSeed '*') $data -Recurse
    } else {
        Write-Host 'record_drive_video: no -StateSeed; an uncalibrated SimSteer will refuse to engage'
    }
    # Saved-settings overrides the scenario asks for (for example navigation off), in the temp copy only.
    $overrides = (& $Python -m tools.record_drive_video --scenario $Scenario --print-settings | Out-String).Trim() | ConvertFrom-Json
    if ($overrides.PSObject.Properties.Count) {
        $settingsFile = Join-Path $data 'settings.json'
        $current = if (Test-Path $settingsFile) { Get-Content $settingsFile -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
        foreach ($p in $overrides.PSObject.Properties) { $current | Add-Member -NotePropertyName $p.Name -NotePropertyValue $p.Value -Force }
        $current | ConvertTo-Json -Depth 10 | Set-Content $settingsFile -Encoding UTF8
    }
    $env:SIMSTEER_DATA_DIR = $data
    # The device-camera hook stays opt-in and off: it keeps the cab on screen and costs frame rate.
    Remove-Item Env:SIMSTEER_DEVICE_FRAMES -ErrorAction SilentlyContinue
    $sim = Start-Process -FilePath $Python -ArgumentList (@('-u', '-m', 'simsteer') + $simArgs) `
        -RedirectStandardOutput $stdout -RedirectStandardError "$stdout.err" -WindowStyle Hidden -PassThru

    # Wait for the first log row; give up only when nothing (log, stdout) has grown for 2 minutes.
    $last = Get-Date; $mark = -1
    while ($true) {
        if ($sim.HasExited) { Stop-With "SimSteer exited early (code $($sim.ExitCode)); see $stdout.err" }
        $size = (Get-ChildItem $data -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
        if ($size -ne $mark) { $mark = $size; $last = Get-Date }
        if ((Test-Path $jsonl) -and (Get-Content $jsonl -TotalCount 1)) { break }
        if (((Get-Date) - $last).TotalSeconds -gt 120) { Stop-With 'SimSteer wrote no log for 2 minutes' }
        Start-Sleep 2
    }

    $helper = @('-m', 'tools.record_drive_video', '--scenario', $Scenario, '--out-dir', $OutDir,
        '--head-sha', $sha, '--branch', $branch, '--jsonl', $jsonl, '--fps', $Fps, '--camera', $Camera,
        '--simsteer-args', ($simArgs -join ' '), '--data-dir', $data)
    foreach ($f in $forbid) { $helper += @('--forbid', $f) }
    if ($pushed) { $helper += '--pushed' }
    if ($Ffmpeg) { $helper += @('--ffmpeg', $Ffmpeg) }
    if ($HudRect) { $helper += @('--hud-move', $HudRect) }
    & $Python @helper
    $code = $LASTEXITCODE
} finally {
    if ($sim -and -not $sim.HasExited) { Stop-Process -Id $sim.Id -Force }
    if ($code -ne 0) {
        # Keep what SimSteer printed so a failed take can be diagnosed after the temp dir is gone.
        $keep = Join-Path $OutDir ("failed-$Scenario-$($sha.Substring(0, 8))-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
        foreach ($f in 'stdout.txt', 'stdout.txt.err') {
            if (Test-Path (Join-Path $data $f)) { Copy-Item (Join-Path $data $f) "$keep.$f" }
        }
    }
    Remove-Item Env:SIMSTEER_DATA_DIR -ErrorAction SilentlyContinue
    Remove-Item $data -Recurse -Force -ErrorAction SilentlyContinue
}
exit $code
