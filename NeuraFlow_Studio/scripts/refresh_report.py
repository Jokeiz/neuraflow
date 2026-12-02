"""Recompute a saved study's recommendation and markdown report after the report code changed.

    python scripts/refresh_report.py .runlogs/study_<name>.json [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuraflow.verification.report import recommendation, study_report_md  # noqa: E402

if __name__ == "__main__":
    for f in sys.argv[1:]:
        p = Path(f)
        d = json.loads(p.read_text())
        d["recommendation"] = recommendation(d.get("verifications") or [], d["spec"])
        p.write_text(json.dumps(d, indent=1, default=float))
        p.with_suffix(".md").write_text(study_report_md(d))
        print("refreshed", p)
