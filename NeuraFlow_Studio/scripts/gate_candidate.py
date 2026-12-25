"""The learning loop's promotion gates, for a person or for CI.

Check every recorded decision against the committed evaluation files (this is what CI runs on every push):
    python scripts/gate_candidate.py --check

Gate a new candidate against the production model and write the decision, with the reason for each gate, into
the candidate's evaluation file and the registry (docs/results/model_registry.json):
    python scripts/gate_candidate.py --candidate ft-v6-edge-e40 --version v6 --edge-label edge --write

The four gates are in neuraflow.surrogate.promotion. --check fails (exit 1) when a recorded decision is not
what the gates give from the files, when the production model was not promoted by a passing decision, or when
the Studio (web/studio/data/data.js) or the CFD workers (services/workers/studio_app.py) screen with a model
other than the registry's production model.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neuraflow.surrogate.promotion import Evidence, decide  # noqa: E402

EVALS = ROOT / "docs" / "results" / "evals"
REGISTRY = ROOT / "docs" / "results" / "model_registry.json"


def _print(dec: dict) -> None:
    print(f"{dec['candidate']} against {dec['production']}: {dec['decision'].upper()}")
    for k, ok in dec["checks"].items():
        print(f"  {'pass' if ok else 'FAIL'}  {k}: {dec['reasons'][k]}")


def studio_production() -> str | None:
    p = ROOT / "web" / "studio" / "data" / "data.js"
    if not p.exists():
        return None
    m = re.search(r'"field_models":\s*\{"production":\s*"([^"]+)"', p.read_text(errors="replace"))
    return m.group(1) if m else None


def worker_model() -> str | None:
    p = ROOT / "services" / "workers" / "studio_app.py"
    m = re.search(r'^FIELD_MODEL\s*=\s*"([^"]+)"', p.read_text(), re.M) if p.exists() else None
    return m.group(1) if m else None


def check(registry: dict, evals: Path = EVALS) -> list[str]:
    """Problems found (an empty list means the registry, the files and the deployed choice agree)."""
    fm = registry["field_model"]
    models, problems = fm["models"], []
    promoted = set()
    for d in fm["decisions"]:
        c, a = models[d["candidate"]], models[d["against"]]
        dec = decide(Evidence.load(evals, c["run"], c.get("checkpoint", "last"), d.get("edge_label")),
                     Evidence.load(evals, a["run"], a.get("checkpoint", "last"), d.get("edge_label")))
        _print(dec)
        if dec["decision"] != d["decision"]:
            problems.append(f"{d['candidate']} against {d['against']}: recorded {d['decision']}, the gates give "
                            f"{dec['decision']} ({', '.join(dec['failed']) or 'all pass'})")
        if dec["decision"] == "promote" == d["decision"]:
            promoted.add(d["candidate"])
    prod = fm["production"]
    if prod not in promoted:
        problems.append(f"production model {prod} has no passing promotion decision in the registry")
    studio = studio_production()
    if studio is not None and studio != prod:
        problems.append(f"the Studio screens with {studio}, the registry says {prod}")
    worker = worker_model()
    if worker is not None and worker != models[prod]["name"]:
        problems.append(f"studio_app.py FIELD_MODEL is {worker}, the registry's production model is "
                        f"{models[prod]['name']}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="recheck every recorded decision (CI)")
    ap.add_argument("--candidate", help="run name of the candidate, e.g. ft-v6-edge-e40")
    ap.add_argument("--version", help="version label to give the candidate in the registry, e.g. v6")
    ap.add_argument("--against", default="", help="version to gate against (default: production)")
    ap.add_argument("--checkpoint", default="last")
    ap.add_argument("--edge-label", default=None, help="label of the held out edge cases, e.g. corner")
    ap.add_argument("--write", action="store_true", help="write the decision to the evaluation file and registry")
    a = ap.parse_args(argv)
    registry = json.loads(REGISTRY.read_text())
    if a.check:
        problems = check(registry)
        for p in problems:
            print("PROBLEM:", p)
        print("registry consistent" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    if not a.candidate:
        ap.error("give --check, or --candidate")
    fm = registry["field_model"]
    against = a.against or fm["production"]
    prod = fm["models"][against]
    dec = decide(Evidence.load(EVALS, a.candidate, a.checkpoint, a.edge_label),
                 Evidence.load(EVALS, prod["run"], prod.get("checkpoint", "last"), a.edge_label))
    _print(dec)
    if a.write:
        if not a.version:
            ap.error("--write needs --version")
        fp = EVALS / f"eval_{a.candidate}_{a.checkpoint}.json"
        ev = json.loads(fp.read_text())
        ev["promotion"] = {"against": prod["run"], "date": dt.date.today().isoformat(),
                           **{k: dec[k] for k in ("decision", "checks", "reasons", "failed")}}
        fp.write_text(json.dumps(ev, indent=1))
        fm["models"][a.version] = {"run": a.candidate, "checkpoint": a.checkpoint,
                                   "name": f"transolver-noslip-{a.version}", "since": dt.date.today().isoformat()}
        fm["decisions"].append({"candidate": a.version, "against": against, "edge_label": a.edge_label,
                                "date": dt.date.today().isoformat(), "decision": dec["decision"],
                                "how": "scripts/gate_candidate.py --write"})
        if dec["decision"] == "promote":
            fm["production"] = a.version
            print(f"registry: {a.version} is now production; set FIELD_MODEL in services/workers/studio_app.py "
                  f"and rebuild the Studio data (scripts/build_studio_web.py), or --check fails")
        REGISTRY.write_text(json.dumps(registry, indent=1) + "\n")
    return 0 if dec["decision"] == "promote" else 2


if __name__ == "__main__":
    sys.exit(main())
