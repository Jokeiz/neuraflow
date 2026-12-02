# Evaluation of the seed study and the longer run of field model version 3 (14 November 2026). The training
# pipeline already scored each run's last weights on the 200 test meshes in one pass; this adds the matched
# surface pass on the test meshes and the 24 CFD verified designs both ways, then copies the files into
# docs/results/evals. Run after scripts\train_v3_seeds_long.ps1 has finished. Start detached:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\eval_v3_seeds_long.ps1 [-Runs ft-mix-e200]
param([string]$Runs = 'ft-mix-e100-s1,ft-mix-e100-s2,ft-mix-e100-s3,ft-mix-e200')    # comma separated
$RunList = $Runs -split ','
Set-Location 'C:\Users\shlok\OneDrive\Desktop\Research Project\NeuraFlow_Studio'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$log = ".runlogs\eval_$($Runs -replace ',', '_').log"
"start $(Get-Date) $Runs" | Out-File $log -Append -Encoding ascii
$app = 'services/workers/train_app.py'
foreach ($run in $RunList) {
    foreach ($j in @(
            @("${app}::evaluate", '--run', $run, '--ckpt', 'last', '--surf-points', '32000', '--surf-tta', '4'),
            @("${app}::evaluate_verified", '--run', $run, '--ckpt', 'last'),
            @("${app}::evaluate_verified", '--run', $run, '--ckpt', 'last', '--surf-points', '32000', '--surf-tta', '4'))) {
        "--- $($j -join ' ')  $(Get-Date)" | Out-File $log -Append -Encoding ascii
        python -m modal run @j *>> $log
        "rc $LASTEXITCODE  $(Get-Date)" | Out-File $log -Append -Encoding ascii
    }
    foreach ($f in "eval_last.json", "eval_last_rows.json", "eval_last_sp32k.json", "eval_last_sp32k_rows.json",
                   "verified_last.json", "verified_last_sp32k.json", "hist.json") {
        $dst = "docs/results/evals/" + ($f -replace '^eval_', "eval_${run}_" -replace '^verified_', "verified_${run}_" -replace '^hist\.json$', "hist_${run}.json")
        python -m modal volume get neuraflow-airfrans "runs/$run/$f" $dst --force *>> $log
    }
}
"all done $(Get-Date)" | Out-File $log -Append -Encoding ascii
