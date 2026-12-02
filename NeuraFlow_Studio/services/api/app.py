"""NeuraFlow Studio REST API (v1).

    create_app(database_url, backend, admin_token) -> FastAPI

Authentication: Authorization: Bearer nfs_<prefix>_<secret>. Users are created by an
administrator (X-Admin-Token) in this release; self sign up comes with the web app.
Heavy work never runs in the API process: it is submitted to a JobBackend and polled.
"""
from __future__ import annotations

import os
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from neuraflow.platform import services as svc
from neuraflow.platform.db import Job, ModelVersion, Study, Trial, make_session_factory
from neuraflow.platform.jobs import JobBackend


# --------------------------------------------------------------------------- schemas
class UserIn(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    name: str = ""
    monthly_budget_usd: float = Field(default=30.0, ge=0, le=1000)


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: str = ""


class StudyIn(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    spec: dict[str, Any]
    budget_usd: float = Field(default=5.0, gt=0, le=100)
    verify_shortlist: bool = False


class ModelIn(BaseModel):
    name: str
    artefact_uri: str
    metrics: dict[str, Any]
    training_data: dict[str, Any] = {}
    git_sha: str = ""


class PromoteIn(BaseModel):
    stage: str


class EvaluateIn(BaseModel):
    """One NACA section at one operating point: four digit [M, P, XX] or five digit [L, P, Q, XX]."""
    digits: list[float] = Field(min_length=3, max_length=4)
    aoa_deg: float = Field(ge=-10.0, le=25.0)
    reynolds: float = Field(gt=1e5, lt=1e8)


_EMULATOR = {}


def emulator(name: str = "airfrans-emulator-v3"):
    if name not in _EMULATOR:
        from neuraflow.surrogate.emulator import load
        _EMULATOR[name] = load(name)
    return _EMULATOR[name]


def study_out(st: Study) -> dict:
    return {"id": st.id, "project_id": st.project_id, "name": st.name, "status": st.status,
            "spec": st.spec, "budget_usd": st.budget_usd, "estimate_usd": st.estimate_usd,
            "model_version": st.model_version, "best_trials": st.best_trials, "shortlist": st.shortlist,
            "summary": st.summary, "created_at": st.created_at.isoformat(),
            "finished_at": st.finished_at.isoformat() if st.finished_at else None}


def trial_out(t: Trial) -> dict:
    return {"number": t.number, "params": t.params, "design": t.design, "status": t.status, "cl": t.cl,
            "cd": t.cd, "ld": t.ld, "thickness": t.thickness, "violation": t.violation,
            "in_distribution": t.in_distribution, "error": t.error}


def job_out(j: Job) -> dict:
    return {"id": j.id, "kind": j.kind, "status": j.status, "target_id": j.target_id, "attempts": j.attempts,
            "error_kind": j.error_kind, "error_message": j.error_message, "cost_usd": j.cost_usd,
            "queued_at": j.queued_at.isoformat(),
            "finished_at": j.finished_at.isoformat() if j.finished_at else None}


def model_out(m: ModelVersion) -> dict:
    return {"name": m.name, "version": m.version, "stage": m.stage, "metrics": m.metrics,
            "artefact_uri": m.artefact_uri, "git_sha": m.git_sha, "created_at": m.created_at.isoformat()}


# --------------------------------------------------------------------------- app
def create_app(database_url: str | None = None, backend: JobBackend | None = None,
               admin_token: str | None = None) -> FastAPI:
    database_url = database_url or os.environ.get("NEURAFLOW_DATABASE_URL", "sqlite:///./neuraflow_studio.db")
    admin_token = admin_token or os.environ.get("NEURAFLOW_ADMIN_TOKEN")
    if backend is None:
        from neuraflow.platform.jobs import ModalBackend
        backend = ModalBackend()
    SessionLocal = make_session_factory(database_url)

    app = FastAPI(title="NeuraFlow Studio API", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.state.backend = backend

    def db():
        s = SessionLocal()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    def user(authorization: str | None = Header(default=None), s: Session = Depends(db)):
        key = authorization[7:] if authorization and authorization.lower().startswith("bearer ") else None
        u = svc.authenticate(s, key)
        if u is None:
            raise HTTPException(401, "missing or invalid API key")
        return u

    def admin(x_admin_token: str | None = Header(default=None)):
        if not admin_token or x_admin_token != admin_token:
            raise HTTPException(403, "admin token required")

    @app.exception_handler(svc.NotFound)
    async def _nf(request: Request, exc):
        raise HTTPException(404, f"not found: {exc}")

    def guard(fn, *a, **k):
        try:
            return fn(*a, **k)
        except svc.NotFound as e:
            raise HTTPException(404, f"not found: {e}") from e
        except svc.Forbidden as e:
            raise HTTPException(404, "not found") from e       # do not reveal other users' ids
        except svc.BudgetExceeded as e:
            raise HTTPException(402, str(e)) from e
        except svc.GateFailed as e:
            raise HTTPException(409, f"promotion gates failed: {e}") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.post("/v1/evaluate")
    def evaluate(body: EvaluateIn, u=Depends(user)):
        """Screen one design now with the coefficient emulator: lift, drag, L/D and their bounds
        in about a millisecond. Labelled screening; out of range designs are flagged."""
        from neuraflow.geometry.naca import NacaSection
        try:
            NacaSection.parse(body.digits)
        except Exception as e:  # noqa: BLE001   (any parse failure is the client's input)
            raise HTTPException(422, f"not a valid NACA section: {e}") from e
        emu = emulator()
        p = emu.predict(body.digits, body.aoa_deg, body.reynolds)
        return {"model": emu.name, "kind": "screening", "verified": False, **p}

    @app.post("/v1/admin/users", dependencies=[Depends(admin)], status_code=201)
    def create_user(body: UserIn, s: Session = Depends(db)):
        u, key = svc.create_user(s, body.email, body.name, body.monthly_budget_usd)
        return {"id": u.id, "email": u.email, "api_key": key, "note": "store the key now, it is not shown again"}

    @app.get("/v1/me")
    def me(u=Depends(user), s: Session = Depends(db)):
        return {"id": u.id, "email": u.email, "name": u.name, "monthly_budget_usd": u.monthly_budget_usd,
                "spent_this_month_usd": svc.month_spend(s, u), "committed_usd": svc.committed_spend(s, u)}

    @app.post("/v1/projects", status_code=201)
    def create_project(body: ProjectIn, u=Depends(user), s: Session = Depends(db)):
        p = svc.create_project(s, u, body.name, body.description)
        return {"id": p.id, "name": p.name, "description": p.description}

    @app.get("/v1/projects")
    def list_projects(u=Depends(user), s: Session = Depends(db)):
        from neuraflow.platform.db import Project
        rows = s.scalars(select(Project).where(Project.owner_id == u.id).order_by(Project.created_at)).all()
        return [{"id": p.id, "name": p.name, "description": p.description} for p in rows]

    @app.get("/v1/projects/{project_id}")
    def get_project(project_id: str, u=Depends(user), s: Session = Depends(db)):
        p = guard(svc.get_project, s, u, project_id)
        return {"id": p.id, "name": p.name, "description": p.description,
                "studies": [study_out(st) for st in p.studies]}

    @app.post("/v1/projects/{project_id}/studies", status_code=202)
    def create_study(project_id: str, body: StudyIn, u=Depends(user), s: Session = Depends(db)):
        st, job = guard(svc.create_study, s, u, app.state.backend, project_id, body.name, body.spec,
                        body.budget_usd, body.verify_shortlist)
        return {"study": study_out(st), "job": job_out(job)}

    @app.get("/v1/studies/{study_id}")
    def get_study(study_id: str, u=Depends(user), s: Session = Depends(db)):
        st = guard(svc.get_study, s, u, study_id)
        job = s.scalar(select(Job).where(Job.target_id == st.id, Job.kind == "study"))
        if job:
            svc.refresh_job(s, app.state.backend, job)
        return study_out(st)

    @app.get("/v1/studies/{study_id}/trials")
    def get_trials(study_id: str, offset: int = 0, limit: int = 100, u=Depends(user), s: Session = Depends(db)):
        st = guard(svc.get_study, s, u, study_id)
        limit = max(1, min(limit, 500))
        rows = s.scalars(select(Trial).where(Trial.study_id == st.id).order_by(Trial.number)
                         .offset(offset).limit(limit)).all()
        return {"items": [trial_out(t) for t in rows], "offset": offset, "limit": limit}

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str, u=Depends(user), s: Session = Depends(db)):
        j = s.get(Job, job_id)
        if j is None:
            raise HTTPException(404, "not found")
        guard(svc.get_project, s, u, j.project_id)
        svc.refresh_job(s, app.state.backend, j)
        return job_out(j)

    @app.post("/v1/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, u=Depends(user), s: Session = Depends(db)):
        return job_out(guard(svc.cancel_job, s, app.state.backend, u, job_id))

    @app.get("/v1/models")
    def list_models(u=Depends(user), s: Session = Depends(db)):
        rows = s.scalars(select(ModelVersion).order_by(ModelVersion.name, ModelVersion.version)).all()
        return [model_out(m) for m in rows]

    @app.post("/v1/models", dependencies=[Depends(admin)], status_code=201)
    def register_model(body: ModelIn, s: Session = Depends(db)):
        return model_out(svc.register_model(s, body.name, body.artefact_uri, body.metrics, body.training_data,
                                            body.git_sha))

    @app.post("/v1/models/{name}/versions/{version}/promote", dependencies=[Depends(admin)])
    def promote(name: str, version: int, body: PromoteIn, s: Session = Depends(db)):
        return model_out(guard(svc.promote_model, s, "admin", name, version, body.stage))

    @app.get("/v1/usage")
    def usage(u=Depends(user), s: Session = Depends(db)):
        return {"month_spend_usd": svc.month_spend(s, u), "committed_usd": svc.committed_spend(s, u),
                "monthly_budget_usd": u.monthly_budget_usd}

    return app
