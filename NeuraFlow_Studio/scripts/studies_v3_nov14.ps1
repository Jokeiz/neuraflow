# Two design studies screened by field model version 3 with its calibrator, in regions no study has visited
# (14 November 2026, this month's Modal credit): thick sections (at least 15 percent) for maximum L/D at a
# Reynolds number of 2 million, and minimum drag at a lift of at least 1.0 at 6 million. Each screens up to 96
# designs and verifies its shortlist of four with OpenFOAM on 16 cores. Start detached:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\studies_v3_nov14.ps1
Set-Location 'C:\Users\shlok\OneDrive\Desktop\Research Project\NeuraFlow_Studio'
foreach ($s in 'study_max_ld_re2e6_t15_v3', 'study_min_cd_re6e6_cl10_v3') {
    $log = ".runlogs\$s.log"
    "start $(Get-Date)" | Out-File $log -Encoding ascii
    Start-Process -WindowStyle Hidden -FilePath 'cmd.exe' -ArgumentList '/c', "set PYTHONUTF8=1&& set PYTHONIOENCODING=utf-8&& python -m modal run --detach services/workers/studio_app.py::study --spec-json examples/$s.json --verify --out docs/results/studies/$($s -replace 'study_', '').json >> $log 2>&1"
    Start-Sleep -Seconds 20
}
