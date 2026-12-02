# Wait for both fluid training runs to finish on Modal, then download their outputs.
# Run detached; writes into 5_Figures\Lab_Figures\fluid_run\
$env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONUTF8 = '1'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$dst = Join-Path $root '5_Figures\Lab_Figures\fluid_run'
New-Item -ItemType Directory -Force $dst | Out-Null
$log = Join-Path $dst 'fetch.log'
"started $(Get-Date -Format s)" | Out-File $log
for ($i = 0; $i -lt 240; $i++) {
  $a = python -m modal volume ls neuraflow-fluid / 2>&1 | Out-String
  $b = python -m modal volume ls neuraflow-fluid-h / 2>&1 | Out-String
  $done = ($a -match '(?m)^plain_fluid_metrics\.json') -and ($b -match '(?m)^hybrid_fluid_metrics\.json')
  "$(Get-Date -Format s) plain=$($a -match '(?m)^plain_fluid_metrics\.json') hybrid=$($b -match '(?m)^hybrid_fluid_metrics\.json')" | Out-File $log -Append
  if ($done) { break }
  Start-Sleep 60
}
foreach ($f in 'plain_fluid_metrics.json','plain_fluid_history.json','plain_fluid_samples.npz','plain_fno_fluid_64.onnx','plain_fluid_best.pt') {
  python -m modal volume get --force neuraflow-fluid "/$f" (Join-Path $dst $f) 2>&1 | Out-File $log -Append
}
foreach ($f in 'hybrid_fluid_metrics.json','hybrid_fluid_history.json','hybrid_fluid_samples.npz','hybrid_fno_fluid_64.onnx','hybrid_fluid_best.pt') {
  python -m modal volume get --force neuraflow-fluid-h "/$f" (Join-Path $dst $f) 2>&1 | Out-File $log -Append
}
"finished $(Get-Date -Format s)" | Out-File $log -Append
'DONE' | Out-File (Join-Path $dst 'DONE.txt')

