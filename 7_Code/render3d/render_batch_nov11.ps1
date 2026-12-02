# Render batch of 11 November 2026: every verified wing turning (CFD against field model v2), the wings with the
# speed field on the light sheet, then the three test cars that have no turntable yet (CFD, the car Transolver,
# side by side). One Blender at a time; start it detached:
#   powershell -NoProfile -ExecutionPolicy Bypass -File 7_Code\render3d\render_batch_nov11.ps1 [-SkipWings] [-SkipCars]
# Every step is resumable: finished stills and frames are skipped when the batch is started again.
param([switch]$SkipWings, [switch]$SkipCars)
Set-Location 'C:\Users\shlok\OneDrive\Desktop\Research Project'
$log = '7_Code\render3d\logs\render_batch_nov11.log'
$B = 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
$W = '5_Figures\Renders3D\wings\studio'
$C = '5_Figures\Renders3D\cars\studio'
$R = '7_Code\cars3d\results\render'
"start $(Get-Date)" | Out-File $log -Append

function PairVideo($cfd, $model, $out, $title, $scale, $name, $fps) {
    $env:NF_COMPOSE_ONLY = '1'
    python 7_Code\render3d\encode_turntable.py --pair $cfd $model $out $title $scale $name *>> $log
    Remove-Item Env:NF_COMPOSE_ONLY
    $frames = Join-Path (Split-Path $out) ("_frames_" + [System.IO.Path]::GetFileNameWithoutExtension($out))
    & $B -b --factory-startup -P 7_Code\render3d\blender_encode.py -- $frames $out $fps *>> $log
}

if (-not $SkipWings) {
    # 1. the speed field on the light sheet, CFD and the field model, hero view of every wing
    python 7_Code\render3d\run_wing_studio.py speed *>> $log
    "wing speed stills done $(Get-Date)" | Out-File $log -Append
    # 2. turntables of wings 1 to 4 (wing 0 was rendered on 2 November), then the side by side videos
    $wings = @(
        @{ k = 1; title = 'Study B winner, NACA 5.099 3.294 12.226 at 3.64 degrees, CFD against field model v2' },
        @{ k = 2; title = 'Study C winner, NACA 3.776 3.235 12.125 at 7.88 degrees, CFD against field model v2' },
        @{ k = 3; title = 'Study D winner, NACA 3.768 7.274 0 12.078 at 4.80 degrees, CFD against field model v2' },
        @{ k = 4; title = 'Study E winner, NACA 5.936 3.442 11.989 at 6.73 degrees (Re 5 million), CFD against field model v2' }
    )
    foreach ($wg in $wings) {
        $k = $wg.k
        python 7_Code\render3d\run_wing_studio.py turntable $k 120 *>> $log
        PairVideo "$W\frames\wing_${k}_cfd_cp_turntable" "$W\frames\wing_${k}_ai_cp_turntable" "$W\videos\wing_${k}_cfd_vs_model_turntable.mp4" $wg.title 'cp' 'Field model v2' 20
        "wing $k video done $(Get-Date)" | Out-File $log -Append
    }
}

if (-not $SkipCars) {
    # 3. the three test cars without a turntable: CFD and the car Transolver, then side by side
    $cars = @(
        @{ id = 'E_S_WWC_WM_550'; title = 'Test car E S WWC WM 550, CFD against the car Transolver' },
        @{ id = 'F_S_WWC_WM_541'; title = 'Test car F S WWC WM 541, CFD against the car Transolver' },
        @{ id = 'N_S_WWC_WM_444'; title = 'Test car N S WWC WM 444, CFD against the car Transolver' }
    )
    foreach ($car in $cars) {
        $id = $car.id
        python 7_Code\render3d\run_studio.py turntable "$R\$id.npz" cfd 180 *>> $log
        python 7_Code\render3d\run_studio.py turntable "$R\$id.npz" ai 180 *>> $log
        PairVideo "$C\frames\${id}_cfd_turntable" "$C\frames\${id}_ai_turntable" "$C\videos\${id}_cfd_vs_model_turntable.mp4" $car.title 'cpcar' 'Car Transolver' 30
        "$id video done $(Get-Date)" | Out-File $log -Append
    }
}
"all done $(Get-Date)" | Out-File $log -Append
