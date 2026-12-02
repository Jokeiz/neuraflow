# Evaluation of the two ablations of the v3 candidate (11 November 2026): ft-mix-e100 (the randomised surface
# share alone, 8 blocks) and ft-deep-e100 (four added blocks alone, v2's point mix). Their full mesh scores
# on the 200 test cases come with the training runs; this adds the matched surface pass and the 24 CFD
# verified designs for ft-mix-e100, the verified designs for ft-deep-e100, and both runs in the point mix
# sweep. Start detached:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\eval_v3_ablation.ps1
Set-Location 'C:\Users\shlok\OneDrive\Desktop\Research Project\NeuraFlow_Studio'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$log = '.runlogs\eval_v3_ablation.log'
"start $(Get-Date)" | Out-File $log -Append
$app = 'services/workers/train_app.py'
foreach ($run in 'ft-mix-e100', 'ft-deep-e100') {      # the full mesh scores the training runs wrote
    python -m modal volume get neuraflow-airfrans "runs/$run/eval_last.json" ".runlogs/eval_${run}_last.json" --force *>> $log
}
$jobs = @(
    @("${app}::evaluate", '--run', 'ft-mix-e100', '--ckpt', 'last', '--surf-points', '32000', '--surf-tta', '4'),
    @("${app}::evaluate_verified", '--run', 'ft-mix-e100', '--ckpt', 'last'),
    @("${app}::evaluate_verified", '--run', 'ft-mix-e100', '--ckpt', 'last', '--surf-points', '32000', '--surf-tta', '4'),
    @("${app}::evaluate_verified", '--run', 'ft-deep-e100', '--ckpt', 'last'),
    @("${app}::mix_sweep", '--runs', 'ft-mix-e100:last,ft-deep-e100:last', '--shares',
      '0,0.0075,0.01,0.015,0.02,0.032,0.045,0.063,0.1', '--out', '.runlogs/mix_sweep_ablation.json')
)
foreach ($j in $jobs) {
    "--- $($j -join ' ')  $(Get-Date)" | Out-File $log -Append
    python -m modal run @j *>> $log
    "rc $LASTEXITCODE  $(Get-Date)" | Out-File $log -Append
}
foreach ($t in 'last', 'last_sp32k') {
    python -m modal volume get neuraflow-airfrans "runs/ft-mix-e100/eval_${t}_rows.json" "docs/results/evals/eval_ft-mix-e100_${t}_rows.json" --force *>> $log
}
python -m modal volume get neuraflow-airfrans "runs/ft-deep-e100/eval_last_rows.json" "docs/results/evals/eval_ft-deep-e100_last_rows.json" --force *>> $log
"all done $(Get-Date)" | Out-File $log -Append
