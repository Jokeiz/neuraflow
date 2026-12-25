"""Platform business logic, independent of the web framework.

Every function takes a SQLAlchemy session; the API layer owns the transaction.
"""
from __future__ import annotations

import datetime as dt

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from neuraflow.optimize.study import StudySpec
from neuraflow.platform import security
from neuraflow.platform.costs import VERIFY, estimate_study
from neuraflow.platform.db import (
    ApiKey,
    AuditLog,
    CfdRun,
    Job,
    ModelVersion,
    Project,
    Study,
    Trial,
    UsageEvent,
    User,
    now,
)
from neuraflow.platform.jobs import JobBackend
from neuraflow.platform.worker import EMULATOR

SCREENING = {"field": "transolver-noslip-v5", "emulator": EMULATOR}      # name: the model that screens
ACTIVE = ("queued", "running")


class NotFound(Exception):
    pass


class Forbidden(Exception):
    pass


class BudgetExceeded(Exception):
    pass


class GateFailed(Exception):
    pass


class Conflict(Exception):
    pass


class RateLimited(Exception):
    pass


def audit(s: Session, actor: str, action: str, target: str, **details) -> None:
    s.add(AuditLog(actor=actor, action=action, target=target, details=details))


# --------------------------------------------------------------------------- users and keys
def create_user(s: Session, email: str, name: str = "", monthly_budget_usd: float = 30.0) -> tuple[User, str]:
    email = email.lower().strip()
    if s.scalar(select(User).where(User.email == email)):
        raise Conflict(f"there is already a user called {email}")
    user = User(email=email, name=name, monthly_budget_usd=monthly_budget_usd)
    s.add(user)
    s.flush()
    full = add_key(s, user)
    audit(s, user.id, "user.create", user.id)
    return user, full


def add_key(s: Session, user: User) -> str:
    """A new key for a user, shown once; the older ones keep working until they are revoked."""
    full, prefix, digest = security.generate_key()
    s.add(ApiKey(user_id=user.id, prefix=prefix, hash=digest))
    s.flush()
    audit(s, "admin", "key.create", prefix)
    return full


def get_user(s: Session, user_id: str) -> User:
    user = s.get(User, user_id)
    if user is None:
        raise NotFound(user_id)
    return user


def revoke_key(s: Session, prefix: str) -> ApiKey:
    key = s.scalar(select(ApiKey).where(ApiKey.prefix == prefix))
    if key is None:
        raise NotFound(prefix)
    if key.revoked_at is None:
        key.revoked_at = now()
        audit(s, "admin", "key.revoke", prefix)
    return key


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
def month_spend(s: Session, user: User | None, at: dt.datetime | None = None) -> float:
    """What a user's projects have cost since the first of the month; every user's with user None."""
    at = at or now()
    start = at.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    q = (select(func.coalesce(func.sum(UsageEvent.cost_usd), 0.0))
         .join(Project, Project.id == UsageEvent.project_id).where(UsageEvent.at >= start))
    if user is not None:
        q = q.where(Project.owner_id == user.id)
    return float(s.scalar(q) or 0.0)


def committed_spend(s: Session, user: User | None) -> float:
    """Estimates of the studies and CFD checks that are queued or running, so work started side by side cannot
    together overrun the budget. Every user's with user None."""
    studies = (select(func.coalesce(func.sum(Study.estimate_usd), 0.0))
               .join(Project, Project.id == Study.project_id).where(Study.status.in_(ACTIVE)))
    checks = (select(Job).join(Project, Project.id == Job.project_id)
              .where(Job.kind == "verify", Job.status.in_(ACTIVE)))
    if user is not None:
        studies, checks = (q.where(Project.owner_id == user.id) for q in (studies, checks))
    return float(s.scalar(studies) or 0.0) + sum(float(j.payload.get("estimate_usd", 0.0)) for j in s.scalars(checks))


def check_budget(s: Session, user: User, cost: float, service_cap_usd: float | None = None) -> None:
    """Refuse work that the user's month, or the whole service's month, can no longer pay for."""
    left = user.monthly_budget_usd - month_spend(s, user) - committed_spend(s, user)
    if cost > left + 1e-9:
        raise BudgetExceeded(f"estimated ${cost:.2f} is above the remaining monthly budget ${max(0.0, left):.2f}")
    if service_cap_usd is not None:
        left = service_cap_usd - month_spend(s, None) - committed_spend(s, None)
        if cost > left + 1e-9:
            raise BudgetExceeded(f"estimated ${cost:.2f} is above what the server may still spend this month "
                                 f"(${max(0.0, left):.2f}); it starts again on the first")


# --------------------------------------------------------------------------- studies
def studies_today(s: Session, user: User) -> int:
    q = (select(func.count(Study.id)).join(Project, Project.id == Study.project_id)
         .where(Project.owner_id == user.id, Study.created_at >= now() - dt.timedelta(days=1)))
    return int(s.scalar(q) or 0)


def create_study(s: Session, user: User, backend: JobBackend, project_id: str, name: str, spec_dict: dict,
                 budget_usd: float, verify_shortlist: bool = False, screening: str = "field",
                 service_cap_usd: float | None = None, studies_per_day: int | None = None) -> tuple[Study, Job]:
    project = get_project(s, user, project_id)
    if screening not in SCREENING:
        raise ValueError(f"screening must be one of {tuple(SCREENING)}")
    try:
        spec = StudySpec.from_dict({**spec_dict, "name": name})
    except (KeyError, TypeError) as e:             # a missing or unknown field is the client's input
        raise ValueError(f"the study could not be read: {e}") from e
    if screening == "emulator" and spec.calibrator not in (None, SCREENING["emulator"]):
        raise ValueError(f"the emulator brings its own bounds: calibrator must be {SCREENING['emulator']}")
    if studies_per_day is not None and studies_today(s, user) >= studies_per_day:
        raise RateLimited(f"{studies_per_day} studies a day is the limit; try again tomorrow")
    est = estimate_study(spec.max_evaluations, spec.shortlist_size if verify_shortlist else 0, spec.batch_size,
                         screening)
    if est["total_usd"] > budget_usd:
        raise BudgetExceeded(f"estimated ${est['total_usd']:.2f} is above the study budget ${budget_usd:.2f}")
    check_budget(s, user, est["total_usd"], service_cap_usd)
    study = Study(project_id=project.id, name=name, spec=spec.to_dict(), budget_usd=budget_usd,
                  estimate_usd=est["total_usd"], status="queued", model_version=SCREENING[screening],
                  summary={"estimate": est, "screening": screening})
    s.add(study)
    s.flush()
    job = Job(project_id=project.id, kind="study", target_id=study.id,
              payload={"study_id": study.id, "spec": spec.to_dict(), "verify_shortlist": verify_shortlist,
                       "screening": screening})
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
    job.error_kind, job.error_message = (out.error_kind or "")[:32] or None, out.error_message
    if job.kind == "verify":
        study = s.get(Study, job.target_id)
        if out.status == "succeeded" and out.result:
            ingest_check_result(s, study, job, out.result)
        else:
            charge(s, job, "cfd_check", elapsed_cost(job))          # a failed solve used the machine too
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
                    details={**(t.get("result") or {}), "uq": t.get("uq"), "values": t.get("values")}))
    study.best_trials = result.get("best", [])
    study.shortlist = result.get("shortlist", [])
    cost = float(result.get("cost_usd", study.estimate_usd))
    study.summary = {**(study.summary or {}), "stopped_because": result.get("stopped_because"),
                     "seconds": result.get("seconds"), "history": result.get("history", []),
                     "verifications": result.get("verifications", []), "cost_usd": cost}
    study.status, study.finished_at = "succeeded", now()
    charge(s, job, "study", cost)


def charge(s: Session, job: Job, resource: str, cost: float) -> None:
    job.cost_usd = round(cost, 4)
    s.add(UsageEvent(project_id=job.project_id, job_id=job.id, resource=resource, quantity=1, unit=job.kind,
                     cost_usd=job.cost_usd))


# --------------------------------------------------------------------------- CFD checks of a study's shortlist
def elapsed_cost(job: Job, at: dt.datetime | None = None) -> float:
    """What a check that did not finish may have cost: the time since it started, never more than its estimate."""
    estimate = float(job.payload.get("estimate_usd", 0.0))
    if job.started_at is None:
        return 0.0
    start = job.started_at if job.started_at.tzinfo else job.started_at.replace(tzinfo=dt.timezone.utc)
    return min(estimate, VERIFY.cost() * max(0.0, ((at or now()) - start).total_seconds()) / VERIFY.seconds)


def checks_of(s: Session, study: Study) -> list[Job]:
    """The latest CFD check of each design of a study, in the order they were first asked for."""
    latest: dict[int, Job] = {}
    for j in s.scalars(select(Job).where(Job.kind == "verify", Job.target_id == study.id).order_by(Job.queued_at)):
        latest[int(j.payload["trial"])] = j
    return list(latest.values())


def create_checks(s: Session, user: User, backend: JobBackend, study_id: str, trials: list[int],
                  service_cap_usd: float | None = None) -> tuple[Study, list[Job]]:
    """Solve shortlisted designs with OpenFOAM. A design whose check is running or done is not solved again; one
    whose check failed may be tried once more."""
    study = get_study(s, user, study_id)
    if study.status != "succeeded":
        raise Conflict("the study has not finished, so it has no shortlist yet")
    allowed = set(study.shortlist or []) | set(study.best_trials or [])
    trials = list(dict.fromkeys(trials))
    for n in trials:
        if n not in allowed:
            raise ValueError(f"trial {n} is not on this study's shortlist, so it can't be checked")
    known = {int(j.payload["trial"]): j for j in checks_of(s, study)}
    new = [n for n in trials if n not in known or known[n].status not in (*ACTIVE, "succeeded")]
    cost = round(VERIFY.cost(), 4)
    if new:                # all of them, before the first one starts: a solve can't be taken back
        check_budget(s, user, cost * len(new), service_cap_usd)
    for n in new:
        trial = s.scalar(select(Trial).where(Trial.study_id == study.id, Trial.number == n))
        job = known[n] = Job(project_id=study.project_id, kind="verify", target_id=study.id,
                             payload={"study_id": study.id, "trial": n, "design": trial.design, "estimate_usd": cost})
        s.add(job)
        s.flush()
        try:
            job.backend_ref = backend.submit("verify", job.payload)
        except Exception as e:                 # recorded on the job, so the solves already started are kept
            job.status, job.finished_at = "failed", now()
            job.error_kind, job.error_message = "not started", f"{type(e).__name__}: {e}"[:2000]
            continue
        job.status, job.started_at, job.attempts = "running", now(), 1
        audit(s, user.id, "check.create", job.id, study=study.id, trial=n, estimate_usd=cost)
        refresh_job(s, backend, job)
    return study, [known[n] for n in trials]


def refresh_study(s: Session, backend: JobBackend, study: Study) -> Study:
    """Collect whatever has finished in the cloud since this study was last looked at."""
    for job in s.scalars(select(Job).where(Job.target_id == study.id, Job.status.in_(ACTIVE))).all():
        refresh_job(s, backend, job)
    return study


def ingest_check_result(s: Session, study: Study, job: Job, result: dict) -> None:
    from neuraflow.verification.report import recommendation, verification_row
    n = int(job.payload["trial"])
    t = s.scalar(select(Trial).where(Trial.study_id == study.id, Trial.number == n))
    d = t.details or {}
    row = verification_row({"number": n, "design": t.design, "cl": t.cl, "cd": t.cd, "ld": t.ld,
                            "thickness": t.thickness, "values": d.get("values"), "uq": d.get("uq")}, result)
    row.update(solved_at=result.get("solved_at"), reused=bool(result.get("reused")))
    summary = dict(study.summary or {})
    rows = {r["trial"]: r for r in summary.get("verifications") or []}
    rows[n] = row
    summary["verifications"] = [rows[k] for k in sorted(rows)]
    summary["recommendation"] = recommendation(summary["verifications"], study.spec)
    study.summary = summary
    of, solve = result.get("openfoam_coefficients") or {}, result.get("solve") or {}
    cost = float(result.get("cost_usd", 0.0))
    s.add(CfdRun(study_id=study.id, trial_number=n, case_name=result.get("name") or "", design=t.design,
                 status="reused" if row["reused"] else "solved", converged=result.get("converged"),
                 cells=(result.get("mesh") or {}).get("cells"), iterations=solve.get("iterations"),
                 cl=result.get("cl"), cd=result.get("cd"), cl_openfoam=of.get("Cl"), cd_openfoam=of.get("Cd"),
                 wall_seconds=result.get("wall_seconds"), cost_usd=cost))
    charge(s, job, "cfd_check", cost)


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
        elif job.kind == "verify":
            charge(s, job, "cfd_check", elapsed_cost(job))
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
