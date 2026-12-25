"""The deployed API: studies screened by the emulator, CFD checks of their shortlist, budgets, limits and keys, and the
database that outlives its container (26 December 2026). The solver itself runs on Modal; here a stand in returns a
result of the same shape."""
import copy
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("optuna")

from fastapi.testclient import TestClient  # noqa: E402

from neuraflow.platform import services as svc  # noqa: E402
from neuraflow.platform import worker  # noqa: E402
from neuraflow.platform.costs import VERIFY, estimate_study  # noqa: E402
from neuraflow.platform.db import CfdRun, Job, UsageEvent, User, make_session_factory, now  # noqa: E402
from neuraflow.platform.jobs import InlineBackend, JobOutcome  # noqa: E402
from neuraflow.platform.store import SnapshotStore  # noqa: E402
from services.api.app import RateLimit, create_app  # noqa: E402
from tests.test_api import ADMIN, make_user  # noqa: E402

CHECK = round(VERIFY.cost(), 4)


def web_spec(n=48, **kw):
    """The study the New study page sends (serverSpec in web/studio/app.js)."""
    return {"space": {"family": 4, "m": [0, 7], "p4": [1.5, 7], "l": [0, 4], "p5": [3, 8], "q_values": [0],
                      "xx": [8, 18], "reynolds": [3e6, 3e6], "aoa": [0, 10],
                      "constraints": [{"quantity": "thickness", "kind": "min", "bound": 0.12},
                                      {"quantity": "cl", "kind": "min", "bound": 0.5}]},
            "objective": "max_ld", "n_initial": 32, "batch_size": 16, "max_evaluations": n, "shortlist_size": 5,
            "diversity": 0.05, "patience_batches": 1000, "require_mesh_ok": False, "seed": 0, "robust": "calibrated",
            "calibrator": "airfrans-emulator-v3", **kw}


def fake_cfd(payload):
    d = payload["design"]
    return {"name": "airFoil2D_SST_" + "_".join(str(v) for v in d["digits"]), "cl": 0.70, "cd": 0.0085, "ld": 82.35,
            "converged": True, "mesh": {"cells": 281000, "mesh_ok": True, "failed_checks": []},
            "solve": {"iterations": 20000}, "openfoam_coefficients": {"Cl": 0.70, "Cd": 0.0085}, "wall_seconds": 1500.0,
            "solved_at": "2026-12-26T02:00:00+00:00", "reused": False, "cost_usd": 0.3686}


class CloudBackend(InlineBackend):
    """Studies finish at once; a CFD check stays running until the test lets it finish."""

    def __init__(self, verify=fake_cfd):
        super().__init__({"study": worker.run_study, "verify": verify})
        self.waiting, self.submitted, self.cancelled = {}, [], []

    def submit(self, kind, payload):
        self.submitted.append(kind)
        if kind != "verify":
            return super().submit(kind, payload)
        ref = f"cloud-{len(self.submitted)}"
        self.outcomes[ref] = JobOutcome("running")
        self.waiting[ref] = copy.deepcopy(payload)
        return ref

    def finish(self):
        for ref, payload in self.waiting.items():
            self.outcomes[ref] = self.outcomes[super().submit("verify", payload)]
        self.waiting = {}

    def cancel(self, ref):
        self.cancelled.append(ref)


@pytest.fixture()
def cloud():
    return CloudBackend()


def server(backend, **kw):
    kw = {"screening": ("emulator",), "service_cap_usd": 3.0, "studies_per_day": 50, **kw}
    return TestClient(create_app("sqlite://", backend=backend, admin_token="test-admin", **kw))


def start(client, h, spec=None, **kw):
    p = client.post("/v1/projects", json={"name": "Studio"}, headers=h).json()
    return client.post(f"/v1/projects/{p['id']}/studies", headers=h,
                       json={"name": "maxLD_Re3e6_t12_cl05_web", "spec": spec or web_spec(), "budget_usd": 1,
                             "screening": "emulator", **kw})


def study_of(client, h, **kw):
    r = start(client, h, **kw)
    assert r.status_code == 202, r.text
    return client.get(f"/v1/studies/{r.json()['study']['id']}", headers=h).json()


# --------------------------------------------------------------------------- what the web page relies on
def test_a_study_from_the_web_page_is_screened_with_bounds(cloud):
    c = server(cloud)
    h = make_user(c, budget=2.0)
    st = study_of(c, h)
    assert st["status"] == "succeeded" and st["screening"] == "emulator" and st["checks"] == []
    assert st["model_version"] == "airfrans-emulator-v3" and st["summary"]["seconds"] > 0
    assert st["shortlist"] and st["best_trials"][0] == st["shortlist"][0]
    items = c.get(f"/v1/studies/{st['id']}/trials?limit=500", headers=h).json()["items"]
    assert [t["number"] for t in items] == list(range(48))
    best = items[st["shortlist"][0]]
    uq = best["uq"]
    assert uq["cl_lo"] <= uq["cl"] and uq["cd"] <= uq["cd_hi"] and uq["cl_lo"] >= 0.5 and best["violation"] == 0
    assert len(best["design"]["digits"]) == 3 and best["design"]["reynolds"] == pytest.approx(3e6, rel=1e-3)
    assert st["created_at"].endswith("+00:00")                 # a browser must not read UTC as local time


def test_a_check_runs_in_the_cloud_and_joins_the_study(cloud):
    c = server(cloud)
    h = make_user(c, budget=2.0)
    st = study_of(c, h)
    n = st["shortlist"][0]
    r = c.post(f"/v1/studies/{st['id']}/verify", json={"trials": [n]}, headers=h)
    assert r.status_code == 202, r.text
    got = c.get(f"/v1/studies/{st['id']}", headers=h).json()
    assert [(k["trial"], k["status"]) for k in got["checks"]] == [(n, "running")]
    assert c.get("/v1/usage", headers=h).json()["committed_usd"] == pytest.approx(CHECK)
    cloud.finish()
    got = c.get(f"/v1/studies/{st['id']}", headers=h).json()
    assert got["checks"][0]["status"] == "succeeded" and got["status"] == "succeeded"
    row = got["summary"]["verifications"][0]
    best = c.get(f"/v1/studies/{st['id']}/trials?limit=500", headers=h).json()["items"][n]
    assert row["trial"] == n and row["verified"] == {"cl": 0.70, "cd": 0.0085, "ld": 82.35}
    assert row["error"]["cd"] == pytest.approx((best["cd"] - 0.0085) / 0.0085)
    assert set(row["bounds_hold"]) == {"cl_lo", "cd_hi", "ld_lo"} and row["reused"] is False
    assert got["summary"]["recommendation"]["trial"] == n
    use = c.get("/v1/usage", headers=h).json()
    assert use["committed_usd"] == 0 and use["month_spend_usd"] == pytest.approx(0.3686, abs=0.01)


def test_a_design_is_not_solved_twice(cloud):
    c = server(cloud)
    h = make_user(c, budget=2.0)
    st = study_of(c, h)
    n = st["shortlist"][0]
    url = f"/v1/studies/{st['id']}/verify"
    c.post(url, json={"trials": [n, n]}, headers=h)
    c.post(url, json={"trials": [n]}, headers=h)                       # while it runs
    cloud.finish()
    c.post(url, json={"trials": [n]}, headers=h)                       # and after it has finished
    assert cloud.submitted.count("verify") == 1
    assert len(c.get(f"/v1/studies/{st['id']}", headers=h).json()["checks"]) == 1


def test_only_a_shortlisted_design_can_be_checked(cloud):
    c = server(cloud)
    a, b = make_user(c, "a@example.com", 2.0), make_user(c, "b@example.com", 2.0)
    st = study_of(c, a)
    other = next(i for i in range(48) if i not in st["shortlist"])
    url = f"/v1/studies/{st['id']}/verify"
    r = c.post(url, json={"trials": [st["shortlist"][0], other]}, headers=a)
    assert r.status_code == 422 and "shortlist" in r.json()["detail"]
    assert c.post(url, json={"trials": []}, headers=a).status_code == 422
    assert c.post(url, json={"trials": st["shortlist"][:1]}, headers=b).status_code == 404
    assert c.post(url, json={"trials": st["shortlist"][:1]}).status_code == 401
    assert "verify" not in cloud.submitted                             # nothing was started on the way


def test_a_failed_check_is_reported_paid_for_and_can_be_tried_again():
    def diverges(payload):
        raise RuntimeError("the solver diverged")
    cloud = CloudBackend(diverges)
    c = server(cloud)
    h = make_user(c, budget=2.0)
    st = study_of(c, h)
    url = f"/v1/studies/{st['id']}"
    c.post(url + "/verify", json={"trials": st["shortlist"][:1]}, headers=h)
    cloud.finish()
    check = c.get(url, headers=h).json()["checks"][0]
    assert check["status"] == "failed" and check["error_kind"] == "RuntimeError"
    assert 0 <= check["cost_usd"] <= CHECK
    cloud.handlers["verify"] = fake_cfd
    c.post(url + "/verify", json={"trials": st["shortlist"][:1]}, headers=h)
    cloud.finish()
    got = c.get(url, headers=h).json()
    assert [k["status"] for k in got["checks"]] == ["succeeded"] and len(got["summary"]["verifications"]) == 1


def test_a_check_that_could_not_start_does_not_lose_the_others(cloud):
    c = server(cloud)
    h = make_user(c, budget=2.0)
    st = study_of(c, h)
    submit = cloud.submit

    def second_fails(kind, payload):
        if cloud.submitted.count("verify") == 1:
            raise ConnectionError("no answer from Modal")
        return submit(kind, payload)
    cloud.submit = second_fails
    c.post(f"/v1/studies/{st['id']}/verify", json={"trials": st["shortlist"][:2]}, headers=h)
    checks = c.get(f"/v1/studies/{st['id']}", headers=h).json()["checks"]
    assert [(k["status"], k["error_kind"]) for k in checks] == [("running", None), ("failed", "not started")]


def test_cancelling_a_check_charges_the_time_it_used(cloud):
    c = server(cloud)
    h = make_user(c, budget=2.0)
    st = study_of(c, h)
    job = c.post(f"/v1/studies/{st['id']}/verify", json={"trials": st["shortlist"][:1]}, headers=h).json()["jobs"][0]
    assert c.post(f"/v1/jobs/{job['id']}/cancel", headers=h).json()["status"] == "cancelled"
    assert len(cloud.cancelled) == 1 and c.get("/v1/usage", headers=h).json()["committed_usd"] == 0


def test_the_cost_of_an_unfinished_check_grows_with_time_up_to_its_estimate():
    t0 = datetime(2026, 12, 26, 1, 0, tzinfo=timezone.utc)
    job = Job(kind="verify", payload={"estimate_usd": CHECK}, started_at=t0.replace(tzinfo=None))
    assert svc.elapsed_cost(job, t0 + timedelta(minutes=15)) == pytest.approx(CHECK / 2, rel=1e-3)
    assert svc.elapsed_cost(job, t0 + timedelta(hours=9)) == CHECK
    assert svc.elapsed_cost(Job(kind="verify", payload={"estimate_usd": CHECK})) == 0


# --------------------------------------------------------------------------- money and limits
def test_checks_stop_at_the_users_monthly_budget(cloud):
    c = server(cloud)
    h = make_user(c, budget=1.0)                                       # two checks fit, a third does not
    st = study_of(c, h)
    url = f"/v1/studies/{st['id']}/verify"
    r = c.post(url, json={"trials": st["shortlist"][:3]}, headers=h)
    assert r.status_code == 402 and cloud.submitted.count("verify") == 0
    assert c.post(url, json={"trials": st["shortlist"][:2]}, headers=h).status_code == 202
    r = c.post(url, json={"trials": st["shortlist"][2:3]}, headers=h)
    assert r.status_code == 402 and "monthly budget" in r.json()["detail"]


def test_the_whole_server_has_a_monthly_cap(cloud):
    c = server(cloud, service_cap_usd=1.0)
    studies = []
    for name in ("a@example.com", "b@example.com"):
        h = make_user(c, name, budget=2.0)
        studies.append((h, study_of(c, h)))
    (a, sa), (b, sb) = studies
    assert c.post(f"/v1/studies/{sa['id']}/verify", json={"trials": sa["shortlist"][:2]}, headers=a).status_code == 202
    r = c.post(f"/v1/studies/{sb['id']}/verify", json={"trials": sb["shortlist"][:1]}, headers=b)
    assert r.status_code == 402 and "server" in r.json()["detail"]
    u = c.get("/v1/admin/usage", headers=ADMIN).json()
    assert u["service_cap_usd"] == 1.0 and u["committed_usd"] == pytest.approx(2 * CHECK) and u["studies"] == 2


def test_last_months_spend_does_not_count():
    s = make_session_factory("sqlite://")()
    user, _ = svc.create_user(s, "a@example.com", "", 2.0)
    p = svc.create_project(s, user, "p")
    old = now().replace(day=1) - timedelta(days=2)
    s.add_all([UsageEvent(project_id=p.id, resource="cfd_check", quantity=1, unit="verify", cost_usd=1.9, at=old),
               UsageEvent(project_id=p.id, resource="cfd_check", quantity=1, unit="verify", cost_usd=0.4)])
    s.flush()
    assert svc.month_spend(s, user) == pytest.approx(0.4) == svc.month_spend(s, None)
    svc.check_budget(s, user, 1.5, service_cap_usd=3.0)
    with pytest.raises(svc.BudgetExceeded):
        svc.check_budget(s, user, 1.7, service_cap_usd=3.0)


def test_the_online_server_offers_the_emulator_only(cloud):
    c = server(cloud)
    h = make_user(c, budget=2.0)
    r = start(c, h, screening="field")
    assert r.status_code == 422 and "emulator" in r.json()["detail"]
    assert start(c, h, screening="magic").status_code == 422
    assert start(c, h, verify_shortlist=True).status_code == 422
    assert cloud.submitted == []


@pytest.mark.parametrize("change", [{"max_evaluations": 5001}, {"max_evaluations": "many"}, {"shortlist_size": 0},
                                    {"max_evaluations": True}, {"calibrator": "transolver-noslip-v5.cal-v1"},
                                    {"objective": "min_noise"}, {"surprise": 1}, {"batch_size": 400}])
def test_a_study_outside_the_limits_is_refused(cloud, change):
    c = server(cloud)
    r = start(c, make_user(c, budget=2.0), web_spec(**change))
    assert r.status_code == 422, r.text
    assert cloud.submitted == []


def test_studies_per_day_are_limited(cloud):
    c = server(cloud, studies_per_day=2)
    h = make_user(c, budget=2.0)
    assert [start(c, h).status_code for _ in range(3)] == [202, 202, 429]


def test_requests_are_limited_and_can_not_be_huge(cloud):
    c = server(cloud, rate_per_minute=5)
    assert [c.get("/healthz").status_code for _ in range(6)] == [200] * 5 + [429]
    c = server(cloud, origins=("https://neuraflow-studio.vercel.app",))
    h = make_user(c, budget=2.0)
    r = c.post("/v1/projects", content=json.dumps({"name": "x" * 200_000}),
               headers={**h, "Content-Type": "application/json", "Origin": "https://neuraflow-studio.vercel.app"})
    assert r.status_code == 413
    assert r.headers["access-control-allow-origin"] == "https://neuraflow-studio.vercel.app"   # the page can read it
    r = c.get("/healthz", headers={"Origin": "https://example.com"})
    assert "access-control-allow-origin" not in r.headers


def test_the_rate_limit_lets_go_after_a_minute():
    t = [0.0]
    limit = RateLimit(2, clock=lambda: t[0])
    assert [limit.allows("a"), limit.allows("a"), limit.allows("a"), limit.allows("b")] == [True, True, False, True]
    t[0] = 61.0
    assert limit.allows("a")


def test_an_emulator_study_costs_next_to_nothing():
    e = estimate_study(5000, 0, 16, "emulator")
    assert 0 < e["total_usd"] < 0.02 and estimate_study(1000, 0, 16)["total_usd"] > 1.0


# --------------------------------------------------------------------------- keys
def test_keys_can_be_added_and_revoked(cloud):
    c = server(cloud)
    first = make_user(c, "a@example.com", 2.0)
    u = c.get("/v1/admin/users", headers=ADMIN).json()[0]
    second = {"Authorization": "Bearer " + c.post(f"/v1/admin/users/{u['id']}/keys", headers=ADMIN).json()["api_key"]}
    assert c.get("/v1/me", headers=first).status_code == c.get("/v1/me", headers=second).status_code == 200
    assert c.post(f"/v1/admin/keys/{u['keys'][0]['prefix']}/revoke", headers=ADMIN).json()["revoked_at"]
    assert c.get("/v1/me", headers=first).status_code == 401 and c.get("/v1/me", headers=second).status_code == 200
    assert c.post("/v1/admin/keys/00000000/revoke", headers=ADMIN).status_code == 404
    assert c.post(f"/v1/admin/users/{u['id']}/budget", json={"monthly_budget_usd": 1}, headers=ADMIN).status_code == 200
    assert c.get("/v1/me", headers=second).json()["monthly_budget_usd"] == 1
    r = c.post("/v1/admin/users", json={"email": "A@example.com"}, headers=ADMIN)
    assert r.status_code == 409                                        # one user per name


def test_admin_routes_are_closed_and_not_advertised(cloud):
    c = server(cloud)
    h = make_user(c, budget=2.0)
    for method, path in (("get", "/v1/admin/users"), ("get", "/v1/admin/usage"), ("post", "/v1/admin/users/x/keys"),
                         ("post", "/v1/admin/keys/x/revoke")):
        assert getattr(c, method)(path, headers=h).status_code == 403, path
    paths = c.get("/openapi.json").json()["paths"]
    assert "/v1/studies/{study_id}/verify" in paths and not [p for p in paths if "admin" in p]


def test_studies_are_listed_newest_first(cloud):
    c = server(cloud)
    a, b = make_user(c, "a@example.com", 2.0), make_user(c, "b@example.com", 2.0)
    ids = [study_of(c, a)["id"] for _ in range(2)]
    items = c.get("/v1/studies", headers=a).json()["items"]
    assert [i["id"] for i in items] == ids[::-1] and items[0]["designs"] == 48 and items[0]["checked"] == 0
    assert c.get("/v1/studies", headers=b).json()["items"] == []


# --------------------------------------------------------------------------- the workers and the database
def test_a_solved_design_is_answered_from_its_stored_result(tmp_path):
    design = {"digits": [2.0, 4.0, 12.0], "reynolds": 3e6, "aoa_deg": 4.0}
    solved, commits = [], []

    def solve(case, root, commit):
        solved.append(case.name)
        r = fake_cfd({"design": design})
        r.update(name=case.name)
        return r
    first = worker.check_design({"design": design}, tmp_path, lambda: commits.append(1), solve)
    again = worker.check_design({"design": design}, tmp_path, lambda: commits.append(1), solve)
    assert len(solved) == 1 and commits
    assert first["reused"] is False and first["solved_at"] and first["cost_usd"] >= 0
    assert again["reused"] is True and again["cost_usd"] == 0 and again["cl"] == first["cl"]
    assert again["solved_at"] == first["solved_at"]
    with pytest.raises(ValueError):
        worker.run_study({"screening": "field", "spec": web_spec()})


def test_a_reused_result_costs_nothing_and_says_so():
    cloud = CloudBackend(lambda p: {**fake_cfd(p), "reused": True, "cost_usd": 0.0})
    app = create_app("sqlite://", backend=cloud, admin_token="test-admin", screening=("emulator",))
    c = TestClient(app)
    h = make_user(c, budget=2.0)
    st = study_of(c, h)
    before = c.get("/v1/usage", headers=h).json()["month_spend_usd"]
    c.post(f"/v1/studies/{st['id']}/verify", json={"trials": st["shortlist"][:1]}, headers=h)
    cloud.finish()
    row = c.get(f"/v1/studies/{st['id']}", headers=h).json()["summary"]["verifications"][0]
    assert row["reused"] is True and row["solved_at"].startswith("2026-12-26")
    assert c.get("/v1/usage", headers=h).json()["month_spend_usd"] == before


def test_the_database_survives_a_new_container(tmp_path, cloud):
    volume, commits = tmp_path / "volume" / "api.db", []

    def container(name):
        store = SnapshotStore(tmp_path / name / "api.db", volume, lambda: commits.append(1))
        found = store.restore()
        app = create_app(store.url, backend=cloud, admin_token="test-admin", screening=("emulator",),
                         on_commit=store.save)
        return found, TestClient(app)
    found, first = container("one")
    assert found is False
    h = make_user(first, budget=2.0)
    st = study_of(first, h)
    first.post(f"/v1/studies/{st['id']}/verify", json={"trials": st["shortlist"][:1]}, headers=h)
    saved = len(commits)
    first.get("/v1/me", headers=h)
    first.get(f"/v1/studies/{st['id']}/trials", headers=h)
    assert len(commits) == saved                                       # reading saves nothing
    cloud.finish()
    found, second = container("two")                                   # the check finished while nobody was looking
    assert found is True
    got = second.get(f"/v1/studies/{st['id']}", headers=h).json()
    assert got["checks"][0]["status"] == "succeeded" and got["summary"]["verifications"]
    assert len(second.get(f"/v1/studies/{st['id']}/trials?limit=500", headers=h).json()["items"]) == 48
    with sqlite3.connect(volume) as db:
        assert db.execute("select count(*) from cfd_runs").fetchone() == (1,)
        assert db.execute("pragma integrity_check").fetchone() == ("ok",)
        stored = " ".join(str(r) for r in db.execute("select prefix, hash from api_keys"))
    assert h["Authorization"].split("_", 2)[2] not in stored           # the key itself is never stored


def test_two_pages_open_on_one_study_store_its_result_once(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    cloud = CloudBackend()
    app = create_app(f"sqlite:///{(tmp_path / 'a.db').as_posix()}", backend=cloud, admin_token="test-admin",
                     screening=("emulator",))
    c = TestClient(app)
    h = make_user(c, budget=2.0)
    st = study_of(c, h)
    c.post(f"/v1/studies/{st['id']}/verify", json={"trials": st["shortlist"][:1]}, headers=h)
    cloud.finish()
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda _: c.get(f"/v1/studies/{st['id']}", headers=h).status_code, range(16)))
    assert set(codes) == {200}
    s = make_session_factory(f"sqlite:///{(tmp_path / 'a.db').as_posix()}")()
    assert s.query(CfdRun).count() == 1 and s.query(User).count() == 1
    assert s.query(UsageEvent).filter_by(resource="cfd_check").count() == 1


def test_the_online_app_defines_what_the_api_starts():
    """Modal is not installed here, so the deployed app is read as text: the functions the API spawns must exist, and
    the server must have a cap and one API container (its database allows no more)."""
    import ast
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "services" / "api" / "modal_app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    values = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              and isinstance(n.targets[0], ast.Name) and n.targets[0].id.isupper() and n.targets[0].id != "STUDIO"
              and n.targets[0].id != "HERE"}
    assert {"run_study", "check_design", "api"} <= names
    assert '{"study": "run_study", "verify": "check_design"}' in src and "max_containers=1" in src
    assert 0 < values["SERVICE_CAP_USD"] <= 5 and "https://neuraflow-studio.vercel.app" in values["ORIGINS"]
