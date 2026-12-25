"""Contract tests of the Studio API beyond the main flows of test_api.py: every route's answer for a missing
key, another user's object, a bad input and paging (December 2026, D7)."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("optuna")

from fastapi.testclient import TestClient  # noqa: E402

from neuraflow.platform.jobs import InlineBackend  # noqa: E402
from services.api.app import create_app  # noqa: E402
from tests.test_api import ADMIN, make_user, run_study_handler, spec_dict  # noqa: E402


@pytest.fixture()
def client():
    app = create_app("sqlite://", backend=InlineBackend({"study": run_study_handler}), admin_token="test-admin")
    return TestClient(app)


def one_study(client, h, n=16):
    p = client.post("/v1/projects", json={"name": "p"}, headers=h).json()
    r = client.post(f"/v1/projects/{p['id']}/studies", json={"name": "s", "spec": spec_dict(n)}, headers=h)
    assert r.status_code == 202, r.text
    return p, r.json()["study"], r.json()["job"]


def test_health_needs_no_key(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json() == {"ok": True}


def test_every_user_route_needs_a_key(client):
    for method, path in (("get", "/v1/me"), ("get", "/v1/projects"), ("post", "/v1/projects"),
                         ("get", "/v1/models"), ("get", "/v1/usage"), ("get", "/v1/studies/x"),
                         ("get", "/v1/jobs/x"), ("post", "/v1/jobs/x/cancel")):
        r = getattr(client, method)(path, **({"json": {"name": "x"}} if method == "post" else {}))
        assert r.status_code == 401, (method, path, r.status_code)


def test_admin_routes_need_the_admin_token(client):
    h = make_user(client)
    body = {"name": "t", "artefact_uri": "volume://w/best.pt", "metrics": {}}
    assert client.post("/v1/models", json=body, headers=h).status_code == 403
    assert client.post("/v1/models", json=body, headers={"X-Admin-Token": "wrong"}).status_code == 403
    assert client.post("/v1/models/t/versions/1/promote", json={"stage": "production"}).status_code == 403


def test_promotion_inputs_are_checked(client):
    body = {"name": "t", "artefact_uri": "volume://w/best.pt",
            "metrics": {"field_mean_rel_l2": 0.05, "cl_spearman": 0.99, "cd_spearman": 0.9, "wall_velocity_max": 0}}
    assert client.post("/v1/models", json=body, headers=ADMIN).status_code == 201
    assert client.post("/v1/models/t/versions/1/promote", json={"stage": "live"}, headers=ADMIN).status_code == 422
    assert client.post("/v1/models/t/versions/9/promote", json={"stage": "staging"},
                       headers=ADMIN).status_code == 404
    bad = dict(body, metrics={**body["metrics"], "wall_velocity_max": 1e-6})
    client.post("/v1/models", json=bad, headers=ADMIN)
    r = client.post("/v1/models/t/versions/2/promote", json={"stage": "production"}, headers=ADMIN)
    assert r.status_code == 409 and "wall velocity" in r.json()["detail"]


def test_other_users_objects_are_not_found(client):
    a, b = make_user(client, "a@example.com"), make_user(client, "b@example.com")
    _, study, job = one_study(client, a)
    for path in (f"/v1/studies/{study['id']}", f"/v1/studies/{study['id']}/trials", f"/v1/jobs/{job['id']}"):
        assert client.get(path, headers=b).status_code == 404, path
    assert client.post(f"/v1/jobs/{job['id']}/cancel", headers=b).status_code == 404
    assert client.get("/v1/jobs/does-not-exist", headers=a).status_code == 404


def test_trials_are_paged_and_the_page_size_is_capped(client):
    h = make_user(client)
    _, study, _ = one_study(client, h, n=24)
    first = client.get(f"/v1/studies/{study['id']}/trials?offset=0&limit=10", headers=h).json()
    rest = client.get(f"/v1/studies/{study['id']}/trials?offset=10&limit=10000", headers=h).json()
    assert len(first["items"]) == 10 and rest["limit"] == 500 and len(rest["items"]) == 14
    numbers = [t["number"] for t in first["items"] + rest["items"]]
    assert numbers == sorted(numbers) and len(set(numbers)) == 24
    assert client.get(f"/v1/studies/{study['id']}/trials?limit=0", headers=h).json()["limit"] == 1


def test_usage_and_me_report_the_budget(client):
    h = make_user(client, budget=12.5)
    me = client.get("/v1/me", headers=h).json()
    use = client.get("/v1/usage", headers=h).json()
    assert me["monthly_budget_usd"] == use["monthly_budget_usd"] == 12.5
    assert use["month_spend_usd"] >= 0 and use["committed_usd"] >= 0


def test_user_input_is_validated(client):
    assert client.post("/v1/admin/users", json={"email": "x"}, headers=ADMIN).status_code == 422
    assert client.post("/v1/admin/users", json={"email": "a@b.c", "monthly_budget_usd": -1},
                       headers=ADMIN).status_code == 422
    h = make_user(client)
    assert client.post("/v1/projects", json={"name": ""}, headers=h).status_code == 422
    p = client.post("/v1/projects", json={"name": "p"}, headers=h).json()
    r = client.post(f"/v1/projects/{p['id']}/studies", json={"name": "s", "spec": spec_dict(), "budget_usd": 0},
                    headers=h)
    assert r.status_code == 422                       # a study needs a budget above zero


def test_five_digit_sections_are_screened(client):
    h = make_user(client)
    r = client.post("/v1/evaluate", json={"digits": [2, 3, 0, 12], "aoa_deg": 4, "reynolds": 3e6}, headers=h)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["kind"] == "screening" and b["cd_lo"] <= b["cd"] <= b["cd_hi"] and b["cl"] > 0
    assert client.post("/v1/evaluate", json={"digits": [2, 4, 12], "aoa_deg": 4, "reynolds": 1e9},
                       headers=h).status_code == 422
