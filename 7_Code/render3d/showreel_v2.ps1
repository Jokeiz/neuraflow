# The second showreel (13 November 2026): frames from the turntables of all five wings and the three cars rendered
# on 11 and 12 November, then encoded with Blender. Run from the project folder:
#     powershell -ExecutionPolicy Bypass -File 7_Code\render3d\showreel_v2.ps1
$ErrorActionPreference = 'Continue'
Set-Location (Split-Path (Split-Path $PSScriptRoot))
$B = 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
$log = '7_Code\render3d\logs\showreel_v2.log'
$frames = '5_Figures\Renders3D\showreel\_frames_showreel_v2'
$out = '5_Figures\Renders3D\showreel\neuraflow_showreel_v2.mp4'
"start $(Get-Date)" | Out-File $log
python 7_Code\render3d\showreel.py --v2 *>> $log
& $B -b --factory-startup -P 7_Code\render3d\blender_encode.py -- $frames $out 30 *>> $log
"done $(Get-Date)" | Out-File $log -Append
