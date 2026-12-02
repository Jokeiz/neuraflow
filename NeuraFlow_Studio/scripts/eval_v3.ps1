# Evaluation of field model v3 candidate ft-deep-mix-e100 (11 November 2026), run after its training:
# the 200 test cases on their full meshes (best and last weights), the matched surface pass (32,000 points,
# 4 passes), and the 24 CFD verified designs both ways. Same commands as for v2, so the gates compare like
# with like. Start detached; it waits for the training client to exit first:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\eval_v3.ps1
Set-Location 'C:\Users\shlok\OneDrive\Desktop\Research Project\NeuraFlow_Studio'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$log = '.runlogs\eval_v3.log'
"waiting for training $(Get-Date)" | Out-File $log -Append
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
       Where-Object { $_.CommandLine -match 'train_v3_deep_mix' }) { Start-Sleep 60 }
"training client finished $(Get-Date)" | Out-File $log -Append
$app = 'services/workers/train_app.py'
$run = 'ft-deep-mix-e100'
$jobs = @(
    @("${app}::evaluate", '--run', $run, '--ckpt', 'last'),
    @("${app}::evaluate", '--run', $run, '--ckpt', 'best'),
    @("${app}::evaluate", '--run', $run, '--ckpt', 'last', '--surf-points', '32000', '--surf-tta', '4'),
    @("${app}::evaluate_verified", '--run', $run, '--ckpt', 'last'),
    @("${app}::evaluate_verified", '--run', $run, '--ckpt', 'last', '--surf-points', '32000', '--surf-tta', '4')
)
foreach ($j in $jobs) {
    "--- $($j -join ' ')  $(Get-Date)" | Out-File $log -Append
    python -m modal run @j *>> $log
    "rc $LASTEXITCODE  $(Get-Date)" | Out-File $log -Append
}
"all done $(Get-Date)" | Out-File $log -Append
