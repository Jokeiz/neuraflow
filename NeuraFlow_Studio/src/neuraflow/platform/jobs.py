"""Job backends: where heavy work runs. The API only records jobs and polls them.

InlineBackend   runs a handler in process at submit time (tests and local development)
ModalBackend    spawns a deployed Modal function and polls its FunctionCall
"""
from __future__ import annotations

import traceback
import uuid
from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass
class JobOutcome:
    status: str                  # running, succeeded, failed, cancelled
    result: dict | None = None
    error_kind: str | None = None
    error_message: str | None = None


class JobBackend(Protocol):
    def submit(self, kind: str, payload: dict) -> str: ...
    def poll(self, ref: str) -> JobOutcome: ...
    def cancel(self, ref: str) -> None: ...


class InlineBackend:
    """Runs jobs immediately with registered handlers: handlers[kind](payload) -> result dict."""

    def __init__(self, handlers: dict[str, Callable[[dict], dict]]):
        self.handlers = handlers
        self.outcomes: dict[str, JobOutcome] = {}

    def submit(self, kind: str, payload: dict) -> str:
        ref = "inline-" + uuid.uuid4().hex[:12]
        try:
            self.outcomes[ref] = JobOutcome("succeeded", result=self.handlers[kind](payload))
        except Exception as e:  # recorded, not raised: the API reports it on the job
            self.outcomes[ref] = JobOutcome("failed", error_kind=type(e).__name__,
                                            error_message="".join(traceback.format_exception_only(type(e), e)).strip())
        return ref

    def poll(self, ref: str) -> JobOutcome:
        return self.outcomes.get(ref, JobOutcome("failed", error_kind="unknown_job"))

    def cancel(self, ref: str) -> None:
        o = self.outcomes.get(ref)
        if o and o.status == "running":
            o.status = "cancelled"


class ModalBackend:
    """Spawns deployed functions of a Modal app; the call id is the job's backend ref. The defaults are the
    neuraflow-studio workers; the deployed API passes its own app and functions (services/api/modal_app.py)."""

    FUNCTIONS = {"study": "run_study_job", "verify": "solve_design", "screen": "screen_design"}

    def __init__(self, app_name: str = "neuraflow-studio", functions: dict[str, str] | None = None):
        self.app_name = app_name
        self.functions = functions or self.FUNCTIONS

    def submit(self, kind: str, payload: dict) -> str:
        import modal
        fn = modal.Function.from_name(self.app_name, self.functions[kind])
        return fn.spawn(payload).object_id

    def poll(self, ref: str) -> JobOutcome:
        import modal
        call = modal.FunctionCall.from_id(ref)
        try:
            return JobOutcome("succeeded", result=call.get(timeout=0))
        except TimeoutError:
            return JobOutcome("running")
        except modal.exception.OutputExpiredError:
            return JobOutcome("failed", error_kind="expired", error_message="result expired before it was read")
        except Exception as e:
            return JobOutcome("failed", error_kind=type(e).__name__, error_message=str(e)[:2000])

    def cancel(self, ref: str) -> None:
        import modal
        modal.FunctionCall.from_id(ref).cancel()
