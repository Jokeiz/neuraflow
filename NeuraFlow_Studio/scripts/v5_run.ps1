# Field model v5 (prepared 27 November 2026). Do not start before 1 December: it runs on December's Modal credit,
# with at most 25 dollars for this work (about 17 for the CFD, 2 to 4 for training and scoring).
#
#   1. CFD of the 40 corner cases (docs/results/v5_corner_cases.json): 32 for training, 8 held out, 16 cores each,
#      about 20 to 25 minutes and 0.40 to 0.45 dollars a case. Results land on the Studio volume in
#      v5_corner_train/<name>/ and v5_corner_test/<name>/ (result.json plus the AirfRANS formatted export).
#   2. cache_v5: the benchmark cache with the converged corner cases added (train_app.py::extend_cache).
#   3. Fine tune v4 for 40 epochs with the training cases (examples/train_v5_corner.json), one A10G.
#   4. Score v5 the way v4 was promoted: the 200 test meshes and the 36 verified designs, one pass, and both v4
#      and v5 on the 8 held out corner cases.
# Then: python scripts/compare_evals.py <v4 eval> <v5 eval>, and the drag on the verified designs, for the four
# promotion gates.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\v5_run.ps1
Set-Location 'C:\Users\shlok\OneDrive\Desktop\Research Project\NeuraFlow_Studio'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
if ((Get-Date) -lt (Get-Date '2026-12-01')) { Write-Error 'December credit only: wait for 1 December.'; exit 1 }
$log = '.runlogs\v5_run.log'
"start $(Get-Date)" | Out-File $log -Append -Encoding ascii
python scripts/modal_spend.py *>> $log

$cases = Get-Content 'docs\results\v5_corner_cases.json' -Raw | ConvertFrom-Json
$train = $cases.train -join ','
$test = $cases.test -join ','
$studio = 'services/workers/studio_app.py'
$app = 'services/workers/train_app.py'
$v4, $v5 = 'ft-mix-e200', 'ft-v5-corner-e40'
$jobs = @(
    @('--detach', "${studio}::solve_names", '--names', $train, '--subdir', 'v5_corner_train'),
    @('--detach', "${studio}::solve_names", '--names', $test, '--subdir', 'v5_corner_test'),
    @("${app}::extend_cache", '--splits', 'v5_corner_train=v5_corner_train,v5_corner_test=v5_corner_test',
      '--out', 'cache_v5'),
    @('--detach', "${app}::train", '--config', 'examples/train_v5_corner.json'),
    @("${app}::evaluate", '--run', $v5, '--ckpt', 'last'),
    @("${app}::evaluate_verified", '--run', $v5, '--ckpt', 'last'),
    @("${app}::evaluate_verified", '--run', $v5, '--ckpt', 'last', '--pattern', 'v5_corner_test/airFoil2D_*',
      '--label', 'corner'),
    @("${app}::evaluate_verified", '--run', $v4, '--ckpt', 'last', '--pattern', 'v5_corner_test/airFoil2D_*',
      '--label', 'corner')
)
foreach ($j in $jobs) {
    "--- $($j -join ' ' | ForEach-Object { if ($_.Length -gt 300) { $_.Substring(0, 300) + ' ...' } else { $_ } })  $(Get-Date)" |
        Out-File $log -Append -Encoding ascii
    python -m modal run @j *>> $log
    "rc $LASTEXITCODE  $(Get-Date)" | Out-File $log -Append -Encoding ascii
    if ($LASTEXITCODE -ne 0) { "stopped: a step failed" | Out-File $log -Append -Encoding ascii; exit 1 }
}
python scripts/modal_spend.py *>> $log
"all done $(Get-Date)" | Out-File $log -Append -Encoding ascii
