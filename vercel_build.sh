#!/usr/bin/env bash
# Assembles the static site Vercel serves: the live lab at /, NeuraFlow Studio at /studio/ and the shared
# design system at /design/ (the same layout as the Modal web app, 7_Code/modal/neuraflow_web.py).
set -euo pipefail
rm -rf dist
mkdir -p dist/studio dist/design
cp -R NeuraFlow_App/. dist/
cp -R NeuraFlow_Studio/web/studio/. dist/studio/
cp -R NeuraFlow_Studio/web/design/. dist/design/
echo "dist: $(find dist -type f | wc -l) files, $(du -sh dist | cut -f1)"
