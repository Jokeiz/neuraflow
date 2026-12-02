"""Is a candidate's score on the 200 test cases different from production's, or inside the noise?

The promotion gates compare point values (ARCHITECTURE section 8). Rank correlations and median errors
over 200 cases carry sampling noise of their own, so this script puts an interval on every difference
with a paired bootstrap: the same resampled test cases score both models, 10,000 times.

    python scripts/paired_bootstrap.py docs/results/evals/eval_ft-wall-e100_last_sp32k_rows.json \
        docs/results/evals/eval_ft-deep-mix-e100_last_rows.json [--out docs/results/evals/bootstrap_v3.json]

The first file is production, the second the candidate (rows files of train_app.py::evaluate).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def rankdata(a):
    """Average ranks along the last axis, ties sharing their mean rank (numpy only, any leading shape)."""
    order = np.argsort(a, axis=-1, kind="stable")
    s = np.take_along_axis(a, order, -1)
    n = a.shape[-1]
    one = np.ones(s.shape[:-1] + (1,), bool)
    starts = np.concatenate([one, s[..., 1:] != s[..., :-1]], -1)      # a run of equal values starts here
    ends = np.concatenate([starts[..., 1:], one], -1)                  # and ends here
    idx = np.broadcast_to(np.arange(n), s.shape)
    first = np.maximum.accumulate(np.where(starts, idx, 0), axis=-1)
    last = np.minimum.accumulate(np.where(ends, idx, n - 1)[..., ::-1], axis=-1)[..., ::-1]
    r = np.empty(a.shape, np.float64)
    np.put_along_axis(r, order, (first + last) / 2.0, -1)
    return r


def spearman(t, p):
    """Rank correlation along the last axis; a resample repeats cases, so ties share their mean rank."""
    rt, rp = rankdata(t), rankdata(p)
    rt = rt - rt.mean(-1, keepdims=True)
    rp = rp - rp.mean(-1, keepdims=True)
    return (rt * rp).sum(-1) / np.sqrt((rt * rt).sum(-1) * (rp * rp).sum(-1))


def r2(t, p):
    return 1 - ((p - t) ** 2).sum(-1) / ((t - t.mean(-1, keepdims=True)) ** 2).sum(-1)


def med_abs_rel(t, p):
    return np.median(np.abs(p - t) / np.abs(t), axis=-1)


def columns(rows):
    return {r["name"]: r for r in rows}


METRICS = {
    "drag rank correlation (Spearman)": ("cd", spearman, +1),
    "drag R2": ("cd", r2, +1),
    "drag median error": ("cd", med_abs_rel, -1),
    "pressure drag median error": ("cd_pressure", med_abs_rel, -1),
    "lift rank correlation (Spearman)": ("cl", spearman, +1),
    "lift median error": ("cl", med_abs_rel, -1),
    "L/D rank correlation (Spearman)": ("ld", spearman, +1),
}


def table(prod_rows, cand_rows, n_boot=10_000, seed=0, common=False):
    a, b = columns(prod_rows), columns(cand_rows)
    names = [n for n in a if n in b]
    if not common and (len(names) != len(a) or len(names) != len(b)):
        raise SystemExit(f"the two files do not score the same cases ({len(a)}, {len(b)}, {len(names)} shared)")

    def col(src, k, which):
        if k == "ld":
            return np.array([src[n][which]["cl"] / abs(src[n][which]["cd"]) for n in names])
        return np.array([src[n][which][k] for n in names])

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(names), size=(n_boot, len(names)))
    out = {"n": len(names), "n_boot": n_boot, "metrics": {}}
    for label, (k, f, sign) in METRICS.items():
        t, pa, pb = col(a, k, "true"), col(a, k, "pred"), col(b, k, "pred")
        va, vb = float(f(t[None], pa[None])[0]), float(f(t[None], pb[None])[0])
        d = f(t[idx], pb[idx]) - f(t[idx], pa[idx])
        lo, hi = np.percentile(d, [5, 95])
        better = sign * (vb - va) > 0
        out["metrics"][label] = {
            "production": va, "candidate": vb, "difference": vb - va, "interval_90": [float(lo), float(hi)],
            "candidate_better": bool(better), "share_of_resamples_candidate_better": float((sign * d > 0).mean()),
            "difference_inside_noise": bool(lo <= 0.0 <= hi)}
    return out


def verified_rows(v: dict) -> list:
    """train_app.py::evaluate_verified output -> rows in the evaluator's true / pred layout."""
    return [{"name": f"{r['study']}/{r['name']}",
             "true": {"cd": r["cd_cfd"], "cl": r["cl_cfd"], "cd_pressure": r["cd_pressure_cfd"]},
             "pred": {"cd": r["cd"], "cl": r["cl"], "cd_pressure": r["cd_pressure"]}} for r in v["rows"]]


def mean_abs_rel(t, p):
    return np.mean(np.abs(p - t) / np.abs(t), axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("production")
    ap.add_argument("candidate")
    ap.add_argument("--out", default="")
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--common", action="store_true",
                    help="score only the cases both files hold (verified files written after 14 November 2026 hold "
                         "the designs of the later studies too)")
    ap.add_argument("--verified", action="store_true",
                    help="the files are evaluate_verified outputs (our CFD verified designs): mean errors, "
                         "the fourth gate")
    a = ap.parse_args()
    prod, cand = json.loads(Path(a.production).read_text()), json.loads(Path(a.candidate).read_text())
    if a.verified:
        prod, cand = verified_rows(prod), verified_rows(cand)
        METRICS.clear()
        METRICS.update({"drag mean error": ("cd", mean_abs_rel, -1), "drag median error": ("cd", med_abs_rel, -1),
                        "pressure drag mean error": ("cd_pressure", mean_abs_rel, -1),
                        "lift mean error": ("cl", mean_abs_rel, -1), "L/D mean error": ("ld", mean_abs_rel, -1)})
    res = table(prod, cand, a.boot, common=a.common)
    res["production_file"], res["candidate_file"] = Path(a.production).name, Path(a.candidate).name
    print(f"| Metric ({res['n']} test cases) | Production | Candidate | Difference | 90 % interval | "
          "Candidate better in |")
    print("|---|---|---|---|---|---|")
    for k, m in res["metrics"].items():
        pct = "error" in k
        f = (lambda v: f"{100 * v:.2f} %") if pct else (lambda v: f"{v:.4f}")
        g = (lambda v: f"{100 * v:+.2f}") if pct else (lambda v: f"{v:+.4f}")
        print(f"| {k} | {f(m['production'])} | {f(m['candidate'])} | {g(m['difference'])} | "
              f"{g(m['interval_90'][0])} to {g(m['interval_90'][1])} | "
              f"{100 * m['share_of_resamples_candidate_better']:.0f} % of resamples |")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
