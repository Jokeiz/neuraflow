# Seed study and longer schedule for field model version 3 (14 November 2026), on this month's Modal credit:
# three more runs of the ft-mix-e100 recipe with training seeds 1 to 3 (the validation split is unchanged), and
# one run of the same recipe over 200 epochs. Each trains on an A10G and scores its last weights on the 200 test
# meshes in the same pipeline; scripts\eval_v3_seeds_long.ps1 adds the matched pass and the verified designs.
# Start detached:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\train_v3_seeds_long.ps1
Set-Location 'C:\Users\shlok\OneDrive\Desktop\Research Project\NeuraFlow_Studio'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
foreach ($cfg in 'train_v3_seed1', 'train_v3_seed2', 'train_v3_seed3', 'train_v3_long_e200') {
    $log = ".runlogs\$cfg.log"
    "start $(Get-Date)" | Out-File $log -Encoding ascii
    Start-Process -WindowStyle Hidden -FilePath 'cmd.exe' -ArgumentList '/c', "set PYTHONUTF8=1&& set PYTHONIOENCODING=utf-8&& python -m modal run --detach services/workers/train_app.py::train --config examples/$cfg.json >> $log 2>&1"
    Start-Sleep -Seconds 20
}
