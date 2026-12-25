"""The learning loop's promotion gates (neuraflow.surrogate.promotion, scripts/gate_candidate.py)."""
import json
from pathlib import Path

import pytest

from neuraflow.surrogate.promotion import Evidence, decide, drag_errors, summary

ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "docs" / "results" / "evals"


def ev(field=0.0127, cd_rank=0.967, cl_rank=0.9999, wall=0.0):
    return {"field_mean": field, "surf_vel_over_freestream": wall, "cd": {"spearman": cd_rank},
            "cl": {"spearman": cl_rank}}


def rows(errors):
    return [{"name": f"d{i}", "cd": 0.01 * (1 + e), "cd_cfd": 0.01} for i, e in enumerate(errors)]


def evidence(run, field=0.0127, cd_rank=0.967, verified=(0.05, -0.04, 0.03), edge=(0.1, -0.12), **kw):
    return Evidence(run=run, evaluation=ev(field, cd_rank, **kw), verified_rows=rows(verified), edge_rows=rows(edge))


def test_summary_and_errors():
    e = drag_errors(rows([0.1, -0.2, 0.05]))
    assert e["d1"] == pytest.approx(-0.2)
    s = summary(e)
    assert s["n"] == 3 and s["max_abs"] == pytest.approx(0.2) and s["median_abs"] == pytest.approx(0.1)
    assert s["mean_signed"] == pytest.approx(-0.05 / 3)
    assert summary({}) == {"n": 0}


def test_better_candidate_is_promoted():
    prod = evidence("prod")
    cand = evidence("cand", field=0.0121, cd_rank=0.971, verified=(0.02, -0.01, 0.03), edge=(0.03, -0.02))
    d = decide(cand, prod)
    assert d["decision"] == "promote" and d["failed"] == []
    assert set(d["checks"]) == {"fields", "ranking", "verified designs", "edge of the data"}


@pytest.mark.parametrize("change, gate", [
    ({"field": 0.0150}, "fields"),                               # 0.23 points worse: beyond the 0.2 allowed
    ({"wall": 1e-6}, "fields"),                                  # velocity at the wall must be exactly zero
    ({"cd_rank": 0.960}, "ranking"),
    ({"cl_rank": 0.9990}, "ranking"),
    ({"verified": (0.06, -0.05, 0.04)}, "verified designs"),
    ({"edge": (0.11, -0.12)}, "edge of the data"),               # the edge must improve, not merely hold
])
def test_each_gate_can_reject(change, gate):
    prod = evidence("prod")
    base = {"field": 0.0121, "cd_rank": 0.971, "verified": (0.02, -0.01, 0.03), "edge": (0.03, -0.02)}
    base.update(change)
    d = decide(evidence("cand", **base), prod)
    assert d["decision"] == "reject"
    assert gate in d["failed"]
    assert d["reasons"][gate]


def test_fields_allowance_is_two_tenths_of_a_point():
    prod = evidence("prod", field=0.0127)
    ok = decide(evidence("c", field=0.0147, cd_rank=0.97, verified=(0.01,), edge=(0.01,)), prod)
    assert ok["checks"]["fields"]
    bad = decide(evidence("c", field=0.01471, cd_rank=0.97, verified=(0.01,), edge=(0.01,)), prod)
    assert not bad["checks"]["fields"]


def test_no_common_verified_design_rejects():
    prod = evidence("prod")
    cand = evidence("cand", field=0.012, cd_rank=0.97)
    cand.verified_rows = [{"name": "other", "cd": 0.01, "cd_cfd": 0.01}]
    d = decide(cand, prod)
    assert d["decision"] == "reject" and "verified designs" in d["failed"]


def test_without_edge_rows_three_gates_decide():
    prod = Evidence("prod", ev(), rows([0.05, 0.04]))
    cand = Evidence("cand", ev(field=0.012, cd_rank=0.97), rows([0.01, 0.02]))
    d = decide(cand, prod)
    assert "edge of the data" not in d["checks"] and d["decision"] == "promote"


@pytest.mark.skipif(not (EVALS / "eval_ft-v5-corner-e40_last.json").exists(), reason="result files not present")
def test_v5_decision_is_reproduced_from_the_committed_files():
    v5 = Evidence.load(EVALS, "ft-v5-corner-e40", edge_label="corner")
    v4 = Evidence.load(EVALS, "ft-mix-e200", edge_label="corner")
    d = decide(v5, v4)
    assert d["decision"] == "promote"
    stored = json.loads((EVALS / "v5_gates.json").read_text())
    assert stored["promote"] is True
    n = d["numbers"]
    assert n["verified"]["n_common"] == stored["verified"]["n_common"] == 36
    assert n["verified"]["candidate"]["mean_abs"] == pytest.approx(stored["verified"]["v5"]["mean_abs"])
    assert n["edge"]["candidate"]["mean_abs"] == pytest.approx(stored["corner"]["v5"]["mean_abs"])
    # the other way round, v4 as a candidate against v5, must be rejected
    assert decide(v4, v5)["decision"] == "reject"


@pytest.mark.skipif(not (ROOT / "docs" / "results" / "model_registry.json").exists(), reason="no registry")
def test_registry_agrees_with_files_and_deployment():
    import importlib.util
    spec = importlib.util.spec_from_file_location("gate_candidate", ROOT / "scripts" / "gate_candidate.py")
    gc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gc)
    reg = json.loads((ROOT / "docs" / "results" / "model_registry.json").read_text())
    assert gc.check(reg) == []
    # a decision the files do not support is caught
    bad = json.loads(json.dumps(reg))
    bad["field_model"]["decisions"][0]["decision"] = "reject"
    problems = gc.check(bad)
    assert any("recorded reject" in p for p in problems)
    assert any("no passing promotion" in p for p in problems)


@pytest.mark.skipif(not (ROOT / "web" / "studio" / "data" / "data.js").exists(), reason="no Studio data file")
def test_the_studio_card_shows_the_gates_of_the_result_files():
    """The Surrogates page's card (how v5 replaced v4) carries the numbers the gates give from the files today."""
    text = (ROOT / "web" / "studio" / "data" / "data.js").read_text(encoding="utf-8")
    card = json.loads(text[text.index("{"):text.rindex("}") + 1])["field_models"]["gates"]
    d = decide(Evidence.load(EVALS, "ft-v5-corner-e40", edge_label="corner"),
               Evidence.load(EVALS, "ft-mix-e200", edge_label="corner"))
    assert card["candidate"] == "v5" and card["against"] == "v4" and card["decision"] == d["decision"] == "promote"
    assert all(r["pass"] for r in card["rows"]) and len(card["rows"]) == len(d["checks"]) == 4
    by_gate = {r["gate"]: r for r in card["rows"]}
    n = d["numbers"]
    assert by_gate["Verified designs"]["after"] == pytest.approx(n["verified"]["candidate"]["mean_abs"])
    assert by_gate["Edge of the data"]["before"] == pytest.approx(n["edge"]["production"]["mean_abs"])
    assert by_gate["Edge of the data"]["after"] == pytest.approx(n["edge"]["candidate"]["mean_abs"])
    assert card["corner"] == {"train": 32, "held_out": 8}
