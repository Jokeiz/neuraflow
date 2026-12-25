"""The promotion rule for a field model candidate, as a function a machine can run: the four gates that have
decided every promotion since October, now run on every push (scripts/gate_candidate.py in CI).

    decision = decide(candidate, production)

candidate and production are Evidence: the benchmark evaluation (eval_<run>_<ckpt>.json), the rows of the
verified designs (verified_<run>_<ckpt>.json) and, when the candidate was trained for a region, the rows of the
held out cases at that edge of the data (verified_<label>_<run>_<ckpt>.json). The gates:

    1. fields: mean field error no worse than production by more than 0.2 points, wall velocity exactly zero
    2. ranking: lift and drag rank correlations on the 200 test meshes no worse
    3. verified designs: mean absolute drag error on the designs both models were scored on no worse
    4. edge of the data: mean absolute drag error on the held out edge cases lower (when edge rows are given)

A candidate is promoted only when every gate passes; the decision carries the reason for each gate, so a
rejection says what failed and by how much.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from neuraflow.surrogate.evaluation import gates as benchmark_gates


@dataclass
class Evidence:
    run: str
    evaluation: dict
    verified_rows: list = field(default_factory=list)
    edge_rows: list = field(default_factory=list)
    checkpoint: str = "last"

    @classmethod
    def load(cls, evals_dir: Path, run: str, checkpoint: str = "last", edge_label: str | None = None) -> "Evidence":
        d = Path(evals_dir)
        ev = json.loads((d / f"eval_{run}_{checkpoint}.json").read_text())
        ver = d / f"verified_{run}_{checkpoint}.json"
        rows = json.loads(ver.read_text())["rows"] if ver.exists() else []
        edge = []
        if edge_label:
            fp = d / f"verified_{edge_label}_{run}_{checkpoint}.json"
            edge = json.loads(fp.read_text())["rows"] if fp.exists() else []
        return cls(run=run, evaluation=ev, verified_rows=rows, edge_rows=edge, checkpoint=checkpoint)


def drag_errors(rows, names=None) -> dict:
    """Relative drag error of each verified design, model over CFD minus one."""
    return {r["name"]: r["cd"] / r["cd_cfd"] - 1.0 for r in rows if names is None or r["name"] in names}


def summary(err: dict) -> dict:
    v = list(err.values())
    if not v:
        return {"n": 0}
    a = sorted(abs(x) for x in v)
    n = len(a)
    med = a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])
    return {"n": n, "mean_abs": sum(a) / n, "median_abs": med, "mean_signed": sum(v) / n, "max_abs": a[-1]}


def _pct(x: float) -> str:
    return f"{100 * x:.2f} %"


def decide(candidate: Evidence, production: Evidence) -> dict:
    """Runs the four gates; returns the decision, every check and its reason, and the numbers behind them."""
    bench = benchmark_gates(candidate.evaluation, production.evaluation)
    c, p = candidate.evaluation, production.evaluation
    checks, reasons = {}, {}

    ok = (bench["checks"]["fields no worse than production by more than 0.2 points"]
          and bench["checks"]["wall velocity exactly zero"])
    checks["fields"] = ok
    reasons["fields"] = (f"field error {_pct(p['field_mean'])} to {_pct(c['field_mean'])} (allowed up to "
                         f"{_pct(p['field_mean'] + 0.002)}), wall velocity {c['surf_vel_over_freestream']:.1e}")

    ok = bench["checks"]["lift rank correlation no worse"] and bench["checks"]["drag rank correlation no worse"]
    checks["ranking"] = ok
    reasons["ranking"] = (f"drag rank {p['cd']['spearman']:.4f} to {c['cd']['spearman']:.4f}, lift rank "
                          f"{p['cl']['spearman']:.4f} to {c['cl']['spearman']:.4f}")

    common = sorted({r["name"] for r in candidate.verified_rows} & {r["name"] for r in production.verified_rows})
    if common:
        sc = summary(drag_errors(candidate.verified_rows, set(common)))
        sp = summary(drag_errors(production.verified_rows, set(common)))
        checks["verified designs"] = sc["mean_abs"] <= sp["mean_abs"]
        reasons["verified designs"] = (f"drag error on the {len(common)} designs both were scored on "
                                       f"{_pct(sp['mean_abs'])} to {_pct(sc['mean_abs'])}")
    else:
        sc = sp = {"n": 0}
        checks["verified designs"] = False
        reasons["verified designs"] = "no verified design scored by both models"

    numbers = {"verified": {"n_common": len(common), "production": sp, "candidate": sc}}
    if candidate.edge_rows or production.edge_rows:
        ec, ep = drag_errors(candidate.edge_rows), drag_errors(production.edge_rows)
        names = sorted(set(ec) & set(ep))
        s_c, s_p = summary({k: ec[k] for k in names}), summary({k: ep[k] for k in names})
        checks["edge of the data"] = bool(names) and s_c["mean_abs"] < s_p["mean_abs"]
        reasons["edge of the data"] = (f"drag error on the {len(names)} held out edge cases "
                                       f"{_pct(s_p.get('mean_abs', float('nan')))} to "
                                       f"{_pct(s_c.get('mean_abs', float('nan')))} (must fall)")
        numbers["edge"] = {"names": names, "production": s_p, "candidate": s_c}

    promote = all(checks.values())
    failed = [k for k, v in checks.items() if not v]
    return {"candidate": candidate.run, "production": production.run, "decision": "promote" if promote else "reject",
            "checks": checks, "reasons": reasons, "failed": failed,
            "benchmark_checks": bench["checks"], "numbers": numbers}
