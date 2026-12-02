"""Turn a study result JSON into a self contained HTML report (no network needed).

python scripts/build_study_viewer.py .runlogs/study_<name>.json [out.html]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE.parent / "web" / "study_viewer_template.html"


def build(study_json: Path, out: Path) -> Path:
    data = json.loads(Path(study_json).read_text())
    html = TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(data, default=float).replace("</", "<\\/")
    out.write_text(html.replace("__STUDY_JSON__", payload), encoding="utf-8")
    return out


if __name__ == "__main__":
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".html")
    print("wrote", build(src, dst))
