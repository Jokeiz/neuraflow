"""Platform business logic, independent of the web framework.

Every function takes a SQLAlchemy session; the API layer owns the transaction.
"""
from __future__ import annotations

import datetime as dt

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from neuraflow.optimize.study import StudySpec
from neuraflow.platform import security
from neuraflow.platform.costs import estimate_study
from neuraflow.platform.db import ApiKey, AuditLog, Job, ModelVersion, Project, Study, Trial, UsageEvent, User, now
from neuraflow.platform.jobs import JobBackend


class NotFound(Exception):
    pass


class Forbidden(Exception):
    pass


class BudgetExceeded(Exception):
    pass


class GateFailed(Exception):
    pass


def audit(s: Session, actor: str, action: str, target: str, **details) -> None:
    s.add(AuditLog(actor=actor, action=action, target=target, details=details))


# --------------------------------------------------------------------------- users and keys
def create_user(s: Session, email: str, name: str = "", monthly_budget_usd: float = 30.0) -> tuple[User, str]:
    user = User(email=email.lower().strip(), name=name, monthly_budget_usd=monthly_budget_usd)
    s.add(user)
    s.flush()
    full, prefix, digest = security.generate_key()
    s.add(ApiKey(user_id=user.id, prefix=prefix, hash=digest))
    audit(s, user.id, "user.create", user.id)
    return user, full


def authenticate(s: Session, full_key: str | None) -> User | None:
    if not full_key:
        return None
    parsed = security.parse_key(full_key)
    if not parsed:
        return None
    prefix, secret = parsed
    key = s.scalar(select(ApiKey).where(ApiKey.prefix == prefix))
    if key is None or key.revoked_at is not None or not security.verify(secret, key.hash):
        return None
    return s.get(User, key.user_id)


# --------------------------------------------------------------------------- projects
def create_project(s: Session, user: User, name: str, description: str = "") -> Project:
    p = Project(owner_id=user.id, name=name, description=description)
    s.add(p)
    s.flush()
    audit(s, user.id, "project.create", p.id)
    return p


def get_project(s: Session, user: User, project_id: str) -> Project:
    p = s.get(Project, project_id)
    if p is None:
        raise NotFound(project_id)
    if p.owner_id != user.id:
        raise Forbidden(project_id)
    return p


def get_study(s: Session, user: User, study_id: str) -> Study:
    st = s.get(Study, study_id)
    if st is None:
        raise NotFound(study_id)
    get_project(s, user, st.project_id)
    return st


# --------------------------------------------------------------------------- spend
def month_spend(s: Session, user: User, at: dt.datetime | None = None) -> float:
    at = at or now()
    start = at.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    q = (select(func.coalesce(func.sum(UsageEvent.cost_usd), 0.0))
         .join(Project, Project.id == UsageEvent.project_id)
         .where(Project.owner_id == user.id, UsageEvent.at >= start))
    return float(s.scalar(q) or 0.0)


def committed_spend(s: Session, user: User) -> float:
    """Estimates of studies that are queued or running, so parallel studies cannot
    together overrun the budget."""
    q = (select(func.coalesce(func.sum(Study.estimate_usd), 0.0))
         .join(Project, Project.id == Study.project_id)
         .where(Project.owner_id == user.id, Study.status.in_(["queued", "running"])))
    return float(s.scalar(q) or 0.0)


# --------------------------------------------------------------------------- studies
def create_study(s: Session, user: User, backend: JobBackend, project_id: str, name: str, spec_dict: dict,
                 budget_usd: float, verify_shortlist: bool = False) -> tuple[Study, Job]:
    project = get_project(s, user, project_id)
    spec = StudySpec.from_dict({**spec_dict, "name": name})
    est = estimate_study(spec.max_evaluations, spec.shortlist_size if verify_shortlist else 0, spec.batch_size)
    if est["total_usd"] > budget_usd:
        raise BudgetExceeded(f"estimated ${est['total_usd']:.2f} is above the study budget ${budget_usd:.2f}")
    remaining = user.monthly_budget_usd - month_spend(s, user) - committed_spend(s, user)
    if est["total_usd"] > remaining:
        raise BudgetExceeded(f"estimated ${est['total_usd']:.2f} is above the remaining monthly "
                             f"budget ${remaining:.2f}")
    study = Study(project_id=project.id, name=name, spec=spec.to_dict(), budget_usd=budget_usd,
                  estimate_usd=est["total_usd"], status="queued", summary={"estimate": est})
    s.add(study)
    s.flush()
    job = Job(project_id=project.id, kind="study", target_id=study.id,
              payload={"study_id": study.id, "spec": spec.to_dict(), "verify_shortlist": verify_shortlist})
    s.add(job)
    s.flush()
    job.backend_ref = backend.submit("study", job.payload)
    job.status, job.started_at, job.attempts = "running", now(), 1
    study.status = "running"
    audit(s, user.id, "study.create", study.id, estimate=est)
    refresh_job(s, backend, job)
    return study, job


def refresh_job(s: Session, backend: JobBackend, job: Job) -> Job:
    if job.status not in ("queued", "running") or not job.backend_ref:
        return job
    out = backend.poll(job.backend_ref)
    if out.status == "running":
        return job
    job.status, job.finished_at = out.status, now()
    job.error_kind, job.error_message = out.error_kind, out.error_message
    if job.kind == "study" and job.target_id:
        study = s.get(Study, job.target_id)
        if out.status == "succeeded" and out.result:
            ingest_study_result(s, study, job, out.result)
        else:
            study.status = "failed" if out.status == "failed" else out.status
            study.finished_at = now()
    return job


def ingest_study_result(s: Session, study: Study, job: Job, result: dict) -> None:
    for t in result.get("trials", []):
        s.add(Trial(study_id=study.id, number=t["number"], params=t["params"], design=t["design"],
                    status=t["status"], cl=t.get("cl"), cd=t.get("cd"), ld=t.get("ld"),
                    thickness=t.get("thickness"), violation=t.get("violation", 0.0),
                    in_distribution=t.get("in_distribution"), error=t.get("error"),
                    details=t.get("result") or {}))
    study.best_trials = result.get("best", [])
    study.shortlist = result.get("shortlist", [])
    cost = float(result.get("cost_usd", study.estimate_usd))
    study.summary = {**(study.summary or {}), "stopped_because": result.get("stopped_because"),
                     "seconds": result.get("seconds"), "history": result.get("history", []),
                     "verifications": result.get("verifications", []), "cost_usd": cost}
    study.status, study.finished_at = "succeeded", now()
    job.cost_usd = cost
    s.add(UsageEvent(project_id=study.project_id, job_id=job.id, resource="study", quantity=1, unit="study",
                     cost_usd=cost))


def cancel_job(s: Session, backend: JobBackend, user: User, job_id: str) -> Job:
    job = s.get(Job, job_id)
    if job is None:
        raise NotFound(job_id)
    get_project(s, user, job.project_id)
    if job.status in ("queued", "running"):
        if job.backend_ref:
            backend.cancel(job.backend_ref)
        job.status, job.finished_at = "cancelled", now()
        if job.kind == "study" and job.target_id:
            st = s.get(Study, job.target_id)
            st.status, st.finished_at = "cancelled", now()
        audit(s, user.id, "job.cancel", job.id)
    return job


# --------------------------------------------------------------------------- model registry
STAGES = ("candidate", "staging", "production", "archived")


def register_model(s: Session, name: str, artefact_uri: str, metrics: dict, training_data: dict | None = None,
                   git_sha: str = "") -> ModelVersion:
    last = s.scalar(select(func.max(ModelVersion.version)).where(ModelVersion.name == name)) or 0
    mv = ModelVersion(name=name, version=last + 1, artefact_uri=artefact_uri, metrics=metrics,
                      training_data=training_data or {}, git_sha=git_sha)
    s.add(mv)
    s.flush()
    return mv


def promotion_gates(candidate: dict, production: dict | None) -> list[str]:
    """Returns the list of failed gates (empty means promotable). Metric names follow the
    Phase 3 evaluation: field_mean_rel_l2, cl_spearman, cd_spearman, wall_velocity_max,
    verified_cd_rel_err."""
    failed = []
    if candidate.get("wall_velocity_max", 1.0) != 0.0:
        failed.append("wall velocity is not zero")
    if production:
        if candidate.get("field_mean_rel_l2", 1.0) > production.get("field_mean_rel_l2", 1.0) + 0.002:
            failed.append("field error worse than production by more than 0.2 points")
        for k in ("cl_spearman", "cd_spearman"):
            if candidate.get(k, 0.0) < production.get(k, 0.0):
                failed.append(f"{k} below production")
        if ("verified_cd_rel_err" in production
                and candidate.get("verified_cd_rel_err", 1.0) > production["verified_cd_rel_err"]):
            failed.append("drag error on the verified set worse than production")
    return failed


def promote_model(s: Session, actor: str, name: str, version: int, stage: str) -> ModelVersion:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    mv = s.scalar(select(ModelVersion).where(ModelVersion.name == name, ModelVersion.version == version))
    if mv is None:
        raise NotFound(f"{name} v{version}")
    if stage == "production":
        prod = s.scalar(select(ModelVersion).where(ModelVersion.name == name, ModelVersion.stage == "production"))
        failed = promotion_gates(mv.metrics, prod.metrics if prod else None)
        if failed:
            raise GateFailed("; ".join(failed))
        if prod and prod.id != mv.id:
            prod.stage = "archived"
    mv.stage = stage
    audit(s, actor, "model.promote", mv.id, stage=stage)
    return mv
