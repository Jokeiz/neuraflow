"""NeuraFlow Studio REST API (v1).

    create_app(database_url, backend, admin_token) -> FastAPI

Authentication: Authorization: Bearer nfs_<prefix>_<secret>. Users and keys are made by an administrator
(X-Admin-Token); there is no self sign up. Heavy work never runs in the API process: it is submitted to a
JobBackend and polled. What a server allows (screening models, budgets, limits) is set by whoever starts it;
services/api/modal_app.py holds the settings of the one online.
"""
from __future__ import annotations

import datetime as dt
import hmac
import os
import threading
import time
from collections import defaultdict, deque
from typing import Any, Callable, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import event, func, select
from sqlalchemy.orm import Session

from neuraflow.platform import services as svc
from neuraflow.platform.db import ApiKey, Job, ModelVersion, Study, Trial, User, make_session_factory
from neuraflow.platform.jobs import JobBackend

DESCRIPTION = """Runs NeuraFlow Studio's design studies on our server and keeps them. A study screens up to 5,000
aerofoil designs with the coefficient emulator in seconds; the designs it shortlists can then be solved with OpenFOAM,
20 to 30 minutes and $0.25 to $0.45 each. Every number says whether it is a screening number or a CFD one.

Every route except `/healthz` needs a key from the NeuraFlow team: `Authorization: Bearer nfs_...`"""
MAX_BODY = 100_000                    # bytes; a study's specification is about one thousand


# --------------------------------------------------------------------------- schemas
class UserIn(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    name: str = ""
    monthly_budget_usd: float = Field(default=30.0, ge=0, le=1000)


class BudgetIn(BaseModel):
    monthly_budget_usd: float = Field(ge=0, le=1000)


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: str = Field(default="", max_length=2000)


class StudyIn(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    spec: dict[str, Any]
    budget_usd: float = Field(default=5.0, gt=0, le=100)
    verify_shortlist: bool = False
    screening: Literal["field", "emulator"] = "field"


class VerifyIn(BaseModel):
    """Trial numbers of shortlisted designs to solve with OpenFOAM."""
    trials: list[int] = Field(min_length=1, max_length=10)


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


def emulator(name: str = svc.EMULATOR):
    if name not in _EMULATOR:
        from neuraflow.surrogate.emulator import load
        _EMULATOR[name] = load(name)
    return _EMULATOR[name]


def iso(t: dt.datetime | None) -> str | None:
    """Times are stored in UTC; SQLite hands them back without saying so, and a browser would read them as local."""
    if t is None:
        return None
    return (t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)).isoformat()


def check_out(j: Job) -> dict:
    return {"trial": j.payload["trial"], "status": j.status, "error_kind": j.error_kind, "job_id": j.id,
            "cost_usd": j.cost_usd, "started_at": iso(j.started_at), "finished_at": iso(j.finished_at)}


def study_out(st: Study, checks: list[Job] | None = None) -> dict:
    return {"id": st.id, "project_id": st.project_id, "name": st.name, "status": st.status,
            "spec": st.spec, "budget_usd": st.budget_usd, "estimate_usd": st.estimate_usd,
            "screening": (st.summary or {}).get("screening", "field"),
            "model_version": st.model_version, "best_trials": st.best_trials, "shortlist": st.shortlist,
            "checks": [check_out(j) for j in checks or []],
            "summary": st.summary, "created_at": iso(st.created_at), "finished_at": iso(st.finished_at)}


def trial_out(t: Trial) -> dict:
    return {"number": t.number, "params": t.params, "design": t.design, "status": t.status, "cl": t.cl,
            "cd": t.cd, "ld": t.ld, "thickness": t.thickness, "violation": t.violation,
            "in_distribution": t.in_distribution, "error": t.error, "uq": (t.details or {}).get("uq")}


def job_out(j: Job) -> dict:
    return {"id": j.id, "kind": j.kind, "status": j.status, "target_id": j.target_id, "attempts": j.attempts,
            "error_kind": j.error_kind, "error_message": j.error_message, "cost_usd": j.cost_usd,
            "queued_at": iso(j.queued_at), "finished_at": iso(j.finished_at)}


def model_out(m: ModelVersion) -> dict:
    return {"name": m.name, "version": m.version, "stage": m.stage, "metrics": m.metrics,
            "artefact_uri": m.artefact_uri, "git_sha": m.git_sha, "created_at": iso(m.created_at)}


def key_out(k: ApiKey) -> dict:
    return {"prefix": k.prefix, "created_at": iso(k.created_at), "revoked_at": iso(k.revoked_at)}


class RateLimit:
    """At most `per_minute` requests a minute from one address, counted in memory: a brake on scripts gone wrong and
    on guessing keys, not a defence against a determined attacker."""

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic):
        self.per_minute, self.clock = per_minute, clock
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def allows(self, who: str) -> bool:
        with self.lock:
            t, q = self.clock(), self.hits[who]
            while q and q[0] <= t - 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(t)
            if len(self.hits) > 5000:                 # forget addresses that have gone quiet
                for k in [k for k, v in self.hits.items() if not v or v[-1] <= t - 60]:
                    del self.hits[k]
            return True


# --------------------------------------------------------------------------- app
def create_app(database_url: str | None = None, backend: JobBackend | None = None, admin_token: str | None = None, *,
               screening: tuple[str, ...] = ("field", "emulator"), service_cap_usd: float | None = None,
               studies_per_day: int | None = None, max_evaluations: int = 5000, rate_per_minute: int | None = None,
               origins: tuple[str, ...] = ("*",), on_commit: Callable[[], None] | None = None) -> FastAPI:
    """on_commit is called after every request that changed the database (the deployed API saves a copy then)."""
    database_url = database_url or os.environ.get("NEURAFLOW_DATABASE_URL", "sqlite:///./neuraflow_studio.db")
    admin_token = admin_token or os.environ.get("NEURAFLOW_ADMIN_TOKEN")
    if backend is None:
        from neuraflow.platform.jobs import ModalBackend
        backend = ModalBackend()
    SessionLocal = make_session_factory(database_url)

    @event.listens_for(SessionLocal, "after_flush")
    def _wrote(s, _):
        s.info["wrote"] = True

    app = FastAPI(title="NeuraFlow Studio API", version="1.0.0", description=DESCRIPTION)
    app.state.backend = backend
    limiter = RateLimit(rate_per_minute) if rate_per_minute else None

    @app.middleware("http")
    async def limits(request: Request, call_next):
        size = request.headers.get("content-length", "0")
        if "transfer-encoding" in request.headers:
            return JSONResponse({"detail": "send the request with its length"}, 411)
        if not size.isdigit() or int(size) > MAX_BODY:
            return JSONResponse({"detail": "the request is too large"}, 413)
        if limiter and not limiter.allows(request.client.host if request.client else "unknown"):
            return JSONResponse({"detail": "too many requests; wait a minute"}, 429, {"Retry-After": "60"})
        return await call_next(request)

    # added after the limits, so it wraps them: a refused request must still be readable by the web page
    app.add_middleware(CORSMiddleware, allow_origins=list(origins), allow_methods=["GET", "POST"],
                       allow_headers=["Authorization", "Content-Type"], max_age=3600)

    def finish(s: Session) -> None:
        """Commit, and save what changed, before the answer leaves: the page asks for the study again at once."""
        s.commit()
        if s.info.pop("wrote", False) and on_commit:
            on_commit()

    def db():
        s = SessionLocal()
        try:
            yield s
            finish(s)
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
        if not admin_token or not hmac.compare_digest((x_admin_token or "").encode(), admin_token.encode()):
            raise HTTPException(403, "admin token required")

    @app.exception_handler(svc.NotFound)
    async def _nf(request: Request, exc):
        return JSONResponse({"detail": f"not found: {exc}"}, 404)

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
        except svc.Conflict as e:
            raise HTTPException(409, str(e)) from e
        except svc.RateLimited as e:
            raise HTTPException(429, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    one_at_a_time = threading.Lock()        # for starting work and taking in results: budgets hold, nothing is doubled

    def collect(s: Session, refresh: Callable[[], Any]) -> None:
        """Take in finished work; with two pages open on one study, its result is still stored once."""
        with one_at_a_time:
            s.expire_all()
            refresh()
            finish(s)

    # ----------------------------------------------------------------------- open to everyone
    @app.get("/", include_in_schema=False)
    def root():
        return {"name": "NeuraFlow Studio API", "docs": "/docs",
                "studio": "https://neuraflow-studio.vercel.app/studio/#/run"}

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    # ----------------------------------------------------------------------- with a key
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

    @app.get("/v1/me")
    def me(u=Depends(user), s: Session = Depends(db)):
        return {"id": u.id, "email": u.email, "name": u.name, "monthly_budget_usd": u.monthly_budget_usd,
                "spent_this_month_usd": svc.month_spend(s, u), "committed_usd": svc.committed_spend(s, u)}

    @app.get("/v1/usage")
    def usage(u=Depends(user), s: Session = Depends(db)):
        return {"month_spend_usd": svc.month_spend(s, u), "committed_usd": svc.committed_spend(s, u),
                "monthly_budget_usd": u.monthly_budget_usd}

    @app.post("/v1/projects", status_code=201)
    def create_project(body: ProjectIn, u=Depends(user), s: Session = Depends(db)):
        p = svc.create_project(s, u, body.name, body.description)
        finish(s)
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
                "studies": [study_out(st, svc.checks_of(s, st)) for st in p.studies]}

    @app.post("/v1/projects/{project_id}/studies", status_code=202)
    def create_study(project_id: str, body: StudyIn, u=Depends(user), s: Session = Depends(db)):
        """Start a study. `spec` is a StudySpec; `screening` names the model that scores the designs."""
        if body.screening not in screening:
            raise HTTPException(422, f"this server screens with the {screening[0]} only")
        for key, most in (("max_evaluations", max_evaluations), ("n_initial", max_evaluations),
                          ("shortlist_size", 20)):
            v = body.spec.get(key, 1)
            if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= most:
                raise HTTPException(422, f"{key} must be a whole number between 1 and {most}")
        if body.screening == "emulator" and body.verify_shortlist:
            raise HTTPException(422, "ask for the CFD checks when the study has finished: POST /v1/studies/{id}/verify")
        with one_at_a_time:
            st, job = guard(svc.create_study, s, u, app.state.backend, project_id, body.name, body.spec,
                            body.budget_usd, body.verify_shortlist, body.screening, service_cap_usd, studies_per_day)
            finish(s)
        return {"study": study_out(st), "job": job_out(job)}

    @app.get("/v1/studies")
    def list_studies(limit: int = 20, u=Depends(user), s: Session = Depends(db)):
        """The newest studies of all your projects, without their designs."""
        from neuraflow.platform.db import Project
        rows = s.scalars(select(Study).join(Project, Project.id == Study.project_id).where(Project.owner_id == u.id)
                         .order_by(Study.created_at.desc()).limit(max(1, min(limit, 100)))).all()
        n = dict(s.execute(select(Trial.study_id, func.count(Trial.id))
                           .where(Trial.study_id.in_([st.id for st in rows])).group_by(Trial.study_id)).all())
        return {"items": [{"id": st.id, "name": st.name, "status": st.status, "created_at": iso(st.created_at),
                           "designs": n.get(st.id, 0), "checked": len((st.summary or {}).get("verifications") or []),
                           "objective": (st.spec or {}).get("objective")} for st in rows]}

    @app.get("/v1/studies/{study_id}")
    def get_study(study_id: str, u=Depends(user), s: Session = Depends(db)):
        st = guard(svc.get_study, s, u, study_id)
        if s.scalar(select(func.count(Job.id)).where(Job.target_id == st.id, Job.status.in_(svc.ACTIVE))):
            collect(s, lambda: svc.refresh_study(s, app.state.backend, st))
        return study_out(st, svc.checks_of(s, st))

    @app.get("/v1/studies/{study_id}/trials")
    def get_trials(study_id: str, offset: int = 0, limit: int = 100, u=Depends(user), s: Session = Depends(db)):
        st = guard(svc.get_study, s, u, study_id)
        limit = max(1, min(limit, 500))
        rows = s.scalars(select(Trial).where(Trial.study_id == st.id).order_by(Trial.number)
                         .offset(max(0, offset)).limit(limit)).all()
        return {"items": [trial_out(t) for t in rows], "offset": offset, "limit": limit}

    @app.post("/v1/studies/{study_id}/verify", status_code=202)
    def verify(study_id: str, body: VerifyIn, u=Depends(user), s: Session = Depends(db)):
        """Solve shortlisted designs with OpenFOAM: 16 cores, 20 to 30 minutes and $0.25 to $0.45 each. The result
        joins the study under `summary.verifications`; `checks` says how each one stands. A design that was solved
        before comes back within seconds and costs nothing."""
        with one_at_a_time:                            # two clicks must not start the same solve twice
            s.expire_all()
            st, jobs = guard(svc.create_checks, s, u, app.state.backend, study_id, body.trials, service_cap_usd)
            finish(s)
        return {"study": study_out(st, svc.checks_of(s, st)), "jobs": [job_out(j) for j in jobs]}

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str, u=Depends(user), s: Session = Depends(db)):
        j = s.get(Job, job_id)
        if j is None:
            raise HTTPException(404, "not found")
        guard(svc.get_project, s, u, j.project_id)
        collect(s, lambda: svc.refresh_job(s, app.state.backend, j))
        return job_out(j)

    @app.post("/v1/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, u=Depends(user), s: Session = Depends(db)):
        j = guard(svc.cancel_job, s, app.state.backend, u, job_id)
        finish(s)
        return job_out(j)

    @app.get("/v1/models")
    def list_models(u=Depends(user), s: Session = Depends(db)):
        rows = s.scalars(select(ModelVersion).order_by(ModelVersion.name, ModelVersion.version)).all()
        return [model_out(m) for m in rows]

    # ----------------------------------------------------------------------- with the admin token
    private = {"dependencies": [Depends(admin)], "include_in_schema": False}

    @app.post("/v1/admin/users", status_code=201, **private)
    def create_user(body: UserIn, s: Session = Depends(db)):
        u, key = guard(svc.create_user, s, body.email, body.name, body.monthly_budget_usd)
        finish(s)
        return {"id": u.id, "email": u.email, "api_key": key, "note": "store the key now, it is not shown again"}

    @app.get("/v1/admin/users", **private)
    def list_users(s: Session = Depends(db)):
        return [{"id": u.id, "email": u.email, "name": u.name, "monthly_budget_usd": u.monthly_budget_usd,
                 "spent_this_month_usd": round(svc.month_spend(s, u), 4), "keys": [key_out(k) for k in u.keys]}
                for u in s.scalars(select(User).order_by(User.created_at))]

    @app.post("/v1/admin/users/{user_id}/keys", status_code=201, **private)
    def add_key(user_id: str, s: Session = Depends(db)):
        key = svc.add_key(s, guard(svc.get_user, s, user_id))
        finish(s)
        return {"id": user_id, "api_key": key, "note": "store the key now, it is not shown again"}

    @app.post("/v1/admin/users/{user_id}/budget", **private)
    def set_budget(user_id: str, body: BudgetIn, s: Session = Depends(db)):
        u = guard(svc.get_user, s, user_id)
        u.monthly_budget_usd = body.monthly_budget_usd
        svc.audit(s, "admin", "user.budget", u.id, monthly_budget_usd=body.monthly_budget_usd)
        finish(s)
        return {"id": u.id, "monthly_budget_usd": u.monthly_budget_usd}

    @app.post("/v1/admin/keys/{prefix}/revoke", **private)
    def revoke_key(prefix: str, s: Session = Depends(db)):
        k = guard(svc.revoke_key, s, prefix)
        finish(s)
        return key_out(k)

    @app.get("/v1/admin/usage", **private)
    def service_usage(s: Session = Depends(db)):
        return {"month_spend_usd": round(svc.month_spend(s, None), 4), "service_cap_usd": service_cap_usd,
                "committed_usd": round(svc.committed_spend(s, None), 4),
                "users": s.scalar(select(func.count(User.id))), "studies": s.scalar(select(func.count(Study.id)))}

    @app.post("/v1/models", status_code=201, **private)
    def register_model(body: ModelIn, s: Session = Depends(db)):
        m = svc.register_model(s, body.name, body.artefact_uri, body.metrics, body.training_data, body.git_sha)
        finish(s)
        return model_out(m)

    @app.post("/v1/models/{name}/versions/{version}/promote", **private)
    def promote(name: str, version: int, body: PromoteIn, s: Session = Depends(db)):
        m = guard(svc.promote_model, s, "admin", name, version, body.stage)
        finish(s)
        return model_out(m)

    return app
