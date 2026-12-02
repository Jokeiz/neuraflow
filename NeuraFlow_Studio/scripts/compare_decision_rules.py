"""Decision rules on one screened pool: which designs would each send to CFD?

    python scripts/compare_decision_rules.py .runlogs/study_<name>.json [--k 2] [--rules naive,chance]

naive      requirements and objective on the surrogate's own prediction
chance     requirements at their conformal bound, objective as predicted (robust = chance)
corrected  requirements and objective on the calibrated values (robust = corrected)
lcb        requirements and objective at their pessimistic bounds (robust = lcb)

Each rule ranks the designs it accepts and keeps the top k that are at least the study's
diversity apart. The script records the picks in the study JSON (key "comparison") and
prints the trial numbers to verify, for example with

    modal run services/workers/studio_app.py::verify_trials --study-json <json> --trials <numbers>

After verification, run it again with --score to add the requirement check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuraflow.geometry.design_space import SearchSpace  # noqa: E402
from neuraflow.optimize.study import OBJECTIVES, normalised, parameter_ranges  # noqa: E402


def value(t: dict, quantity: str, side: str, how: str) -> float:
    """how: raw, bound (the pessimistic side) or corrected."""
    if quantity == "thickness":
        return t["thickness"]
    if how == "raw":
        return t[quantity]
    if how == "corrected":
        return t["uq"][quantity]
    return t["uq"][f"{quantity}_{side}"]


RULES = {"naive": ("raw", "raw"), "chance": ("bound", "raw"), "corrected": ("corrected", "corrected"),
         "lcb": ("bound", "bound")}       # (requirements, objective)


def accepted(t: dict, constraints: list[dict], rule: str) -> bool:
    if t["status"] != "complete":
        return False
    how = RULES[rule][0]
    for c in constraints:
        v = value(t, c["quantity"], "lo" if c["kind"] == "min" else "hi", how)
        if (c["kind"] == "min" and v < c["bound"]) or (c["kind"] == "max" and v > c["bound"]):
            return False
    return True


def picks(d: dict, rule: str, k: int) -> list[int]:
    spec = d["spec"]
    space = SearchSpace.from_dict(spec["space"])
    ranges = parameter_ranges(space)
    key, direction = OBJECTIVES[spec["objective"]][0]
    side = "lo" if direction == "maximize" else "hi"
    pool = [t for t in d["trials"] if accepted(t, spec["space"].get("constraints", []), rule)]
    pool.sort(key=lambda t: value(t, key, side, RULES[rule][1]), reverse=direction == "maximize")
    chosen: list[dict] = []
    for t in pool:
        x = normalised(t["params"], ranges)
        if all(math.dist(x, normalised(c["params"], ranges)) >= spec.get("diversity", 0.0) for c in chosen):
            chosen.append(t)
        if len(chosen) >= k:
            break
    return [t["number"] for t in chosen]


def requirement_check(d: dict) -> dict:
    reqs = [c for c in d["spec"]["space"].get("constraints", []) if c["quantity"] != "thickness"]
    rows = [r for r in d.get("verifications") or [] if r.get("verified") and r.get("converged")]
    by_rule: dict[str, dict] = {}
    picked = (d.get("comparison") or {}).get("picked_by", {})
    for r in rows:
        v = r["verified"]
        ok = all((v[c["quantity"]] >= c["bound"]) if c["kind"] == "min" else (v[c["quantity"]] <= c["bound"])
                 for c in reqs)
        for rule in (picked.get(str(r["trial"])) or picked.get(r["trial"]) or "").split(" and "):
            if rule:
                s = by_rule.setdefault(rule, {"n": 0, "met": 0, "trials": []})
                s["n"] += 1
                s["met"] += ok
                s["trials"].append({"trial": r["trial"], "met": ok, "verified": v})
    met = sum(all((r["verified"][c["quantity"]] >= c["bound"]) if c["kind"] == "min"
                  else (r["verified"][c["quantity"]] <= c["bound"]) for c in reqs) for r in rows)
    return {"n": len(rows), "met": met, "by_rule": by_rule}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study_json")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--rules", default="naive,chance", help=f"comma separated, from {list(RULES)}")
    ap.add_argument("--score", action="store_true", help="add the requirement check after verification")
    args = ap.parse_args()
    path = Path(args.study_json)
    d = json.loads(path.read_text())
    if not args.score:
        p = {rule: picks(d, rule, args.k) for rule in args.rules.split(",")}
        picked_by: dict[str, str] = {}
        for rule, nums in p.items():
            for n in nums:
                picked_by[str(n)] = f"{picked_by[str(n)]} and {rule}" if str(n) in picked_by else rule
        d["comparison"] = {"rules": p, "picked_by": picked_by, "k": args.k}
        print("  ".join(f"{rule} picks: {nums}" for rule, nums in p.items()))
        print("verify:", ",".join(str(n) for n in sorted({n for v in p.values() for n in v})))
    else:
        d["requirement_check"] = requirement_check(d)
        print(json.dumps(d["requirement_check"], indent=1, default=float))
    path.write_text(json.dumps(d, indent=1, default=float))


if __name__ == "__main__":
    main()
