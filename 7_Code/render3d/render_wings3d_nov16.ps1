# Renders of the finite wing design study (16 November 2026): hero and top stills of the study winner and the
# rectangular NACA 2412 baseline, then a turntable of the winner. Start detached; progress in render_wings3d.log.
$B = 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
$root = 'C:\Users\shlok\OneDrive\Desktop\Research Project'
$S = "$root\7_Code\render3d\blender_wing3d.py"
$out = "$root\5_Figures\Wings3D\renders"
$log = "$root\5_Figures\Wings3D\render_wings3d.log"
"start $(Get-Date)" | Out-File $log -Encoding ascii
foreach ($name in 'wing3d_winner', 'wing3d_baseline') {
    foreach ($view in 'hero', 'top') {
        & $B -b --factory-startup -P $S -- --case "$root\5_Figures\Wings3D\scenes\$name.json" --out $out --view $view --res 1920x1080 --samples 128 *>> $log
    }
}
& $B -b --factory-startup -P $S -- --case "$root\5_Figures\Wings3D\scenes\wing3d_winner.json" --out $out --view hero --res 1280x720 --samples 64 --frames 96 *>> $log
"done $(Get-Date)" | Out-File $log -Append -Encoding ascii
