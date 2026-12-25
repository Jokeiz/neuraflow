# The link preview and the app icons of the site, drawn from the HTML files beside this script (December 2026).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File "7_Code\app\site_images\make_site_images.ps1"
#
# Chrome draws them (headless, nothing is opened), Python with Pillow scales and saves them:
#   NeuraFlow_App/og-image.jpg                 1200 x 630, what a shared link shows
#   NeuraFlow_App/icons/icon-192.png, icon-512.png, icon-maskable-512.png, apple-touch-icon.png
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$app = Join-Path (Resolve-Path (Join-Path $here '..\..\..')) 'NeuraFlow_App'
$chrome = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
$tmp = Join-Path $env:TEMP 'nf_site_images'; New-Item -ItemType Directory -Force $tmp | Out-Null
function Shot([string]$page, [string]$size) {
    $out = Join-Path $tmp ($page -replace '\.html$', '.png')
    Remove-Item $out -ErrorAction SilentlyContinue
    $url = ([uri](Join-Path $here $page)).AbsoluteUri
    $a = @('--headless=new', '--disable-gpu', '--hide-scrollbars', '--allow-file-access-from-files', '--force-device-scale-factor=1',
           '--default-background-color=00000000', "--user-data-dir=$tmp\profile", "--window-size=$size", '--virtual-time-budget=4000',
           "--screenshot=$out", $url)
    Start-Process -FilePath $chrome -ArgumentList ($a | ForEach-Object { '"' + $_ + '"' }) -Wait -WindowStyle Hidden
    if (-not (Test-Path $out)) { throw "no screenshot of $page" }
}
Shot 'og.html' '1200,630'; Shot 'icon_plain.html' '1024,1024'; Shot 'icon_maskable.html' '1024,1024'
$py = @"
import sys, os
from PIL import Image
tmp, app = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(app, 'icons'), exist_ok=True)
Image.open(os.path.join(tmp, 'og.png')).convert('RGB').crop((0, 0, 1200, 630)).save(os.path.join(app, 'og-image.jpg'), quality=88, optimize=True, progressive=True)
plain = Image.open(os.path.join(tmp, 'icon_plain.png')).convert('RGBA')
mask = Image.open(os.path.join(tmp, 'icon_maskable.png')).convert('RGB')
for im, name, n in ((plain, 'icon-192.png', 192), (plain, 'icon-512.png', 512), (mask, 'icon-maskable-512.png', 512), (mask, 'apple-touch-icon.png', 180)):
    im.resize((n, n), Image.LANCZOS).save(os.path.join(app, 'icons', name), optimize=True)
print({f: os.path.getsize(os.path.join(app, f)) for f in ('og-image.jpg', 'icons/icon-192.png', 'icons/icon-512.png', 'icons/icon-maskable-512.png', 'icons/apple-touch-icon.png')})
"@
$pyf = Join-Path $tmp 'save.py'; Set-Content $pyf $py -Encoding utf8
python $pyf $tmp $app
