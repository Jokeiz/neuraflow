import pytest

pytest.importorskip("fastapi")
pytest.importorskip("optuna")

from fastapi.testclient import TestClient  # noqa: E402

from neuraflow.geometry.design_space import Constraint, SearchSpace  # noqa: E402
from neuraflow.optimize.study import StudyRunner, StudySpec  # noqa: E402
from neuraflow.platform.jobs import InlineBackend  # noqa: E402
from services.api.app import create_app  # noqa: E402
from tests.test_study import batch  # noqa: E402

ADMIN = {"X-Admin-Token": "test-admin"}


def run_study_handler(payload: dict) -> dict:
    spec = StudySpec.from_dict(payload["spec"])
    res = StudyRunner(spec, batch).run()
    d = res.to_dict()
    d["cost_usd"] = 0.0
    return d


@pytest.fixture()
def client():
    app = create_app("sqlite://", backend=InlineBackend({"study": run_study_handler}), admin_token="test-admin")
    return TestClient(app)


def make_user(client, email="shlok@example.com", budget=30.0):
    r = client.post("/v1/admin/users", json={"email": email, "name": "Shlok", "monthly_budget_usd": budget},
                    headers=ADMIN)
    assert r.status_code == 201, r.text
    return {"Authorization": "Bearer " + r.json()["api_key"]}


def spec_dict(max_evaluations=32):
    space = SearchSpace(family=4, m=(0.0, 6.0), p4=(2.0, 6.0), xx=(8.0, 18.0), reynolds=(3e6, 3e6),
                        aoa=(0.0, 8.0), constraints=[Constraint("thickness", "min", 0.12)])
    d = StudySpec(name="x", space=space, n_initial=8, batch_size=8, max_evaluations=max_evaluations).to_dict()
    d.pop("name")
    return d


def test_auth_required(client):
    assert client.get("/v1/me").status_code == 401
    assert client.get("/v1/me", headers={"Authorization": "Bearer nfs_deadbeef_nope"}).status_code == 401
    assert client.post("/v1/admin/users", json={"email": "a@b.c"}).status_code == 403


def test_full_study_flow(client):
    h = make_user(client)
    p = client.post("/v1/projects", json={"name": "Wing sections"}, headers=h).json()
    r = client.post(f"/v1/projects/{p['id']}/studies",
                    json={"name": "max L/D at Re 3e6", "spec": spec_dict(), "budget_usd": 5.0}, headers=h)
    assert r.status_code == 202, r.text
    study = r.json()["study"]
    assert study["estimate_usd"] > 0
    got = client.get(f"/v1/studies/{study['id']}", headers=h).json()
    assert got["status"] == "succeeded"
    assert got["best_trials"] and got["shortlist"]
    trials = client.get(f"/v1/studies/{study['id']}/trials", headers=h).json()["items"]
    assert len(trials) == 32
    assert all(t["thickness"] >= 0.12 - 1e-9 for t in trials if t["status"] == "complete")
    job = client.get(f"/v1/jobs/{r.json()['job']['id']}", headers=h).json()
    assert job["status"] == "succeeded"


def test_projects_are_private(client):
    a = make_user(client, "a@example.com")
    b = make_user(client, "b@example.com")
    p = client.post("/v1/projects", json={"name": "secret"}, headers=a).json()
    assert client.get(f"/v1/projects/{p['id']}", headers=b).status_code == 404
    assert client.get("/v1/projects", headers=b).json() == []


def test_budget_is_enforced(client):
    h = make_user(client, budget=0.05)
    p = client.post("/v1/projects", json={"name": "tight"}, headers=h).json()
    r = client.post(f"/v1/projects/{p['id']}/studies",
                    json={"name": "too big", "spec": spec_dict(96), "budget_usd": 50.0}, headers=h)
    assert r.status_code == 402
    r = client.post(f"/v1/projects/{p['id']}/studies",
                    json={"name": "over study budget", "spec": spec_dict(96), "budget_usd": 0.01}, headers=h)
    assert r.status_code == 402


def test_invalid_spec_rejected(client):
    h = make_user(client)
    p = client.post("/v1/projects", json={"name": "bad"}, headers=h).json()
    bad = spec_dict()
    bad["space"]["aoa"] = [-10, 20]
    r = client.post(f"/v1/projects/{p['id']}/studies", json={"name": "bad", "spec": bad}, headers=h)
    assert r.status_code == 422


def test_model_registry_gates(client):
    make_user(client)
    base = {"name": "transolver", "artefact_uri": "volume://neuraflow-weights/best.pt",
            "metrics": {"field_mean_rel_l2": 0.0501, "cl_spearman": 0.9994, "cd_spearman": 0.733,
                        "wall_velocity_max": 0.0}}
    v1 = client.post("/v1/models", json=base, headers=ADMIN).json()
    assert v1["version"] == 1
    assert client.post("/v1/models/transolver/versions/1/promote", json={"stage": "production"},
                       headers=ADMIN).status_code == 200
    worse = dict(base, metrics={**base["metrics"], "cd_spearman": 0.70})
    client.post("/v1/models", json=worse, headers=ADMIN)
    r = client.post("/v1/models/transolver/versions/2/promote", json={"stage": "production"}, headers=ADMIN)
    assert r.status_code == 409 and "cd_spearman" in r.json()["detail"]
    better = dict(base, metrics={**base["metrics"], "cd_spearman": 0.80})
    client.post("/v1/models", json=better, headers=ADMIN)
    assert client.post("/v1/models/transolver/versions/3/promote", json={"stage": "production"},
                       headers=ADMIN).status_code == 200
    stages = {m["version"]: m["stage"] for m in client.get("/v1/models", headers=ADMIN | make_user(
        client, "z@example.com")).json()}
    assert stages == {1: "archived", 2: "candidate", 3: "production"}


def test_cancel(client):
    h = make_user(client)
    p = client.post("/v1/projects", json={"name": "c"}, headers=h).json()
    r = client.post(f"/v1/projects/{p['id']}/studies", json={"name": "s", "spec": spec_dict()}, headers=h).json()
    # inline jobs finish at once, so cancelling a finished job is a no op
    j = client.post(f"/v1/jobs/{r['job']['id']}/cancel", headers=h).json()
    assert j["status"] == "succeeded"


def test_evaluate_with_the_emulator(client):
    h = make_user(client)
    assert client.post("/v1/evaluate", json={"digits": [2, 4, 12], "aoa_deg": 4, "reynolds": 3e6}).status_code == 401
    r = client.post("/v1/evaluate", json={"digits": [3.661, 4.043, 13.436], "aoa_deg": 4.96, "reynolds": 3e6},
                    headers=h)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["kind"] == "screening" and b["verified"] is False and b["in_range"] is True
    assert abs(b["cd"] - 0.01183) / 0.01183 < 0.02 and b["cd_lo"] <= b["cd"] <= b["cd_hi"]
    far = client.post("/v1/evaluate", json={"digits": [2, 4, 12], "aoa_deg": 22, "reynolds": 3e6}, headers=h).json()
    assert far["in_range"] is False
    assert client.post("/v1/evaluate", json={"digits": [2, 4], "aoa_deg": 4, "reynolds": 3e6},
                       headers=h).status_code == 422
