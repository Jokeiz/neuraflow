@echo off
title WebGPU Physics Lab - Local Server (port 8090)
pushd "%~dp0"
echo ==================================================
echo   WebGPU Physics Lab
echo   Serving THIS folder at:
echo   http://localhost:8090/index.html
echo   (Keep this window open during your demo.)
echo ==================================================
echo.
python --version >nul 2>&1
if %errorlevel%==0 (
  start "WebGPU Physics Server 8090" cmd /k "python -m http.server 8090"
) else (
  start "WebGPU Physics Server 8090" cmd /k "py -m http.server 8090"
)
timeout /t 3 >nul
start "" msedge "http://localhost:8090/index.html"
exit
