# Headless screenshots of the Studio web app (Windows, Chrome), for checking layouts.
#   powershell -File scripts/shoot_web.ps1 -Pages "overview,explore" -Width 1440 -Height 1000
param([string]$Pages = "overview", [int]$Width = 1440, [int]$Height = 1000)
$chrome = "C:\Program Files\Google\Chrome\Application\chrome.exe"
$base = Split-Path -Parent $PSScriptRoot
$out = Join-Path $base ".runlogs\shots"
New-Item -ItemType Directory -Force -Path $out | Out-Null
foreach ($p in $Pages.Split(",")) {
  $name = ($p -replace "/", "_")
  $url = "file:///" + ($base -replace "\\", "/" -replace " ", "%20") + "/web/studio/index.html#/" + $p
  $log = & $chrome --headless=new --disable-gpu --hide-scrollbars --no-first-run --enable-logging=stderr --v=0 `
    --window-size=$Width,$Height --virtual-time-budget=5000 "--user-data-dir=$env:TEMP\nfchrome2" `
    "--screenshot=$out\$name.png" $url 2>&1 | Out-String
  $errs = ($log -split "`n") | Where-Object { $_ -match "CONSOLE" }
  "{0}: {1}" -f $name, ($(if ($errs) { $errs -join " | " } else { "no console messages" }))
}
