# The 1 December 2026 run, started once by the Windows task "NeuraFlow v5 run and deploy (1 Dec 2026)".
# Approved by Shlok on 28 November 2026. It uses December's Modal credit only (at most 25 dollars for this work).
#
#   1. Publish the updates that wait locally: the lab's retrained heat and wave networks and the car total drag
#      in the Studio (python -m modal deploy 7_Code/modal/neuraflow_web.py), then check the public files.
#   2. Field model v5 (scripts/v5_run.ps1): CFD of the 40 corner cases, cache_v5, the fine tune, the scoring.
#      Not started if December's Modal spend is already above 5 dollars.
#   3. Free local steps for the gates: copy the scores into docs/results/evals, fetch the per case rows, run
#      compare_evals.py and the paired bootstraps. Promotion is decided afterwards, in a chat with Claude.
#
# Runs once: a second start finds .runlogs\dec1_run.started and stops, so the CFD is never paid for twice.
# Log: .runlogs\dec1_run.log (and .runlogs\v5_run.log for the pipeline itself).

$studio = 'C:\Users\shlok\OneDrive\Desktop\Research Project\NeuraFlow_Studio'
$root = Split-Path $studio -Parent
Set-Location $studio
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$log = Join-Path $studio '.runlogs\dec1_run.log'
function Note($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File $log -Append -Encoding ascii }

if ((Get-Date) -lt (Get-Date '2026-12-01')) { Note 'refused: December credit only, wait for 1 December'; exit 1 }
$marker = Join-Path $studio '.runlogs\dec1_run.started'
if (Test-Path $marker) { Note 'refused: this run has already started once (see .runlogs\dec1_run.started)'; exit 1 }
"started $(Get-Date)" | Out-File $marker -Encoding ascii
Note 'start'

# keep the laptop awake while this process runs (released when it ends; power settings are not changed)
try {
    Add-Type -Namespace NF -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
    [NF.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null
} catch { Note "could not keep the laptop awake: $($_.Exception.Message)" }

# ---- 1. publish the waiting updates -------------------------------------------------------------------------
Note 'deploy: python -m modal deploy 7_Code/modal/neuraflow_web.py'
Push-Location $root
python -m modal deploy 7_Code/modal/neuraflow_web.py *>> $log
$rc = $LASTEXITCODE
Pop-Location
Note "deploy rc $rc"
if ($rc -eq 0) {
    Start-Sleep -Seconds 20
    try {
        $h = Invoke-WebRequest -Uri 'https://shlokrikki--neuraflow.modal.run/fno_heat.onnx' -Method Head -UseBasicParsing -TimeoutSec 120
        $w = Invoke-WebRequest -Uri 'https://shlokrikki--neuraflow.modal.run/fno_wave.onnx' -Method Head -UseBasicParsing -TimeoutSec 120
        Note "public fno_heat.onnx $($h.Headers['Content-Length']) bytes (new: 5654381), fno_wave.onnx $($w.Headers['Content-Length']) bytes (new: 5654345)"
        $p = Invoke-WebRequest -Uri 'https://shlokrikki--neuraflow.modal.run/' -UseBasicParsing -TimeoutSec 120
        Note "public lab page carries the new network comment: $($p.Content -match 'Both networks were retrained in')"
    } catch { Note "public check failed: $($_.Exception.Message)" }
}

# ---- 2. field model v5 ----------------------------------------------------------------------------------------
$spend = Join-Path $studio ".runlogs\spend_$(Get-Date -Format 'yyyyMMdd_HHmm')_start.json"
python scripts/modal_spend.py --out $spend *>> $log
if (Test-Path $spend) {
    $s = Get-Content $spend -Raw | ConvertFrom-Json
    Note "December Modal spend before v5: $($s.total_usd) USD"
    if ([double]$s.total_usd -gt 5) { Note 'v5 not started: December spend is already above 5 USD (budget rule)'; exit 2 }
} else { Note 'billing report not available, going on with the planned run (about 19 USD)' }

Note 'v5: scripts/v5_run.ps1 (log .runlogs\v5_run.log)'
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $studio 'scripts\v5_run.ps1') *>> $log
$rc = $LASTEXITCODE
Note "v5_run rc $rc"
if ($rc -ne 0) { Note 'v5 stopped before the end: see .runlogs\v5_run.log; resume in a chat, without redoing finished CFD'; exit 3 }

# ---- 3. free local steps for the gates ------------------------------------------------------------------------
$E = 'docs\results\evals'
foreach ($f in 'eval_ft-v5-corner-e40_last.json', 'verified_ft-v5-corner-e40_last.json',
               'verified_corner_ft-v5-corner-e40_last.json', 'verified_corner_ft-mix-e200_last.json',
               'extend_cache_cache_v5.json') {
    if (Test-Path ".runlogs\$f") { Copy-Item ".runlogs\$f" "$E\$f" -Force } else { Note "missing .runlogs\$f" }
}
python -m modal volume get neuraflow-airfrans runs/ft-v5-corner-e40/eval_last_rows.json docs/results/evals/eval_ft-v5-corner-e40_last_rows.json --force *>> $log
python scripts/compare_evals.py docs/results/evals/eval_ft-mix-e200_last.json docs/results/evals/eval_ft-v5-corner-e40_last.json *> .runlogs\v5_gates.txt
python scripts/paired_bootstrap.py docs/results/evals/eval_ft-mix-e200_last_rows.json docs/results/evals/eval_ft-v5-corner-e40_last_rows.json --out docs/results/evals/bootstrap_v5_vs_v4.json *>> $log
python scripts/paired_bootstrap.py --verified --common docs/results/evals/verified_ft-mix-e200_last.json docs/results/evals/verified_ft-v5-corner-e40_last.json --out docs/results/evals/bootstrap_v5_verified_vs_v4.json *>> $log
python scripts/modal_spend.py --out (Join-Path $studio ".runlogs\spend_$(Get-Date -Format 'yyyyMMdd_HHmm')_end.json") *>> $log
Note 'all done: gates in .runlogs\v5_gates.txt; promotion waits for a chat with Claude'
