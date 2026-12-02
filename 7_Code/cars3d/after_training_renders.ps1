# Studio renders of the car Transolver's prediction, after the training run's render cars are in
# 7_Code\cars3d\results\render (see AFTER_TRAINING.md). One Blender at a time; start it detached:
#   powershell -NoProfile -ExecutionPolicy Bypass -File 7_Code\cars3d\after_training_renders.ps1
# Writes 5_Figures\Renders3D\cars\studio (stills, panels, galleries, side by side videos) and the showreel.
# -SkipStills starts at the turntables (when the stills, panels and galleries are already made).
param([switch]$SkipStills)
Set-Location 'C:\Users\shlok\OneDrive\Desktop\Research Project'
$log = '7_Code\render3d\logs\after_training_renders.log'
$B = 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
$R = '7_Code\cars3d\results\render'
$C = '5_Figures\Renders3D\cars\studio'
"start $(Get-Date)" | Out-File $log -Append

# 1. the model and the difference for every render car, hero view
if (-not $SkipStills) {
    python 7_Code\render3d\run_studio.py stills $R 'ai,err' *>> $log
    $env:NF_CAR_OUT = (Resolve-Path $C).Path
    python 7_Code\render3d\compose_cars.py panels $R *>> $log
    python 7_Code\render3d\compose_cars.py gallery $R ai *>> $log
    python 7_Code\render3d\compose_cars.py gallery $R err *>> $log
    Remove-Item Env:NF_CAR_OUT
    "stills done $(Get-Date)" | Out-File $log -Append
}

# 2. turntables of the model for the cars that have a CFD turntable, then CFD and the model side by side
$cars = @(
    @{ id = 'F_D_WM_WW_1877'; title = 'Test car F D WM WW 1877, CFD against the car Transolver' },
    @{ id = 'N_S_WW_WM_256'; title = 'Test car N S WW WM 256, CFD against the car Transolver' },
    @{ id = 'E_S_WW_WM_615'; title = 'Test car E S WW WM 615, CFD against the car Transolver' }
)
foreach ($car in $cars) {             # not $c: PowerShell names ignore case, $c would overwrite $C
    $id = $car.id
    $title = $car.title
    if (-not (Test-Path "$C\frames\${id}_cfd_turntable")) { continue }
    python 7_Code\render3d\run_studio.py turntable "$R\$id.npz" ai 180 *>> $log
    $env:NF_COMPOSE_ONLY = '1'
    python 7_Code\render3d\encode_turntable.py --pair "$C\frames\${id}_cfd_turntable" "$C\frames\${id}_ai_turntable" "$C\videos\${id}_cfd_vs_model_turntable.mp4" "$title" *>> $log
    Remove-Item Env:NF_COMPOSE_ONLY
    & $B -b --factory-startup -P 7_Code\render3d\blender_encode.py -- "$C\videos\_frames_${id}_cfd_vs_model_turntable" "$C\videos\${id}_cfd_vs_model_turntable.mp4" 30 *>> $log
    "$id video done $(Get-Date)" | Out-File $log -Append
}

# 3. the showreel again, now with the model
python 7_Code\render3d\showreel.py *>> $log
& $B -b --factory-startup -P 7_Code\render3d\blender_encode.py -- "5_Figures\Renders3D\showreel\_frames_showreel" "5_Figures\Renders3D\showreel\neuraflow_showreel.mp4" 30 *>> $log
"all done $(Get-Date)" | Out-File $log -Append
