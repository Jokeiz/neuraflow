"""The Studio's API, online on Modal (26 December 2026).

    api             the FastAPI app of services/api/app.py, at https://shlokrikki--neuraflow-api.modal.run
    run_study       a study screened by the emulator (2 cores, seconds)
    check_design    one OpenFOAM solve of a shortlisted design (16 cores, about half an hour)

    python scripts/api_admin.py init                      once: the server's two secrets
    python -m modal deploy services/api/modal_app.py
    python scripts/api_admin.py user shlok --budget 2     a key for a person, written to a file

What this server allows is set below: the emulator screens (no GPU), a user has the monthly budget the admin gave,
and the whole server stops at SERVICE_CAP_USD a month, so a lost key can't use up the project's Modal credit. The
database is SQLite on the volume neuraflow-api-state (neuraflow.platform.store), which is why there is only ever one
API container. Nothing runs, and nothing is charged, while nobody uses it.
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
STUDIO = HERE.parents[1] if len(HERE.parents) > 1 else Path("/root")

APP = "neuraflow-api"
SERVICE_CAP_USD = 3.0
STUDIES_PER_DAY = 50
REQUESTS_PER_MINUTE = 240
MAX_CHECKS_AT_ONCE = 2
ORIGINS = ("https://neuraflow-studio.vercel.app", "https://shlokrikki--neuraflow.modal.run",
           "http://127.0.0.1:8099", "http://localhost:8099")


def with_source(image: modal.Image) -> modal.Image:
    return (image.env({"PYTHONPATH": "/root/src:/root", "PYVISTA_OFF_SCREEN": "true"})
            .add_local_dir(str(STUDIO / "src" / "neuraflow"), remote_path="/root/src/neuraflow",
                           ignore=["**/__pycache__/**"]))


api_image = (
    with_source(modal.Image.debian_slim(python_version="3.11")
                .pip_install("fastapi==0.142.2", "pydantic==2.13.5", "sqlalchemy==2.0.54", "numpy<2", "scipy<1.14"))
    .add_local_file(str(STUDIO / "services" / "__init__.py"), "/root/services/__init__.py")
    .add_local_file(str(STUDIO / "services" / "api" / "__init__.py"), "/root/services/api/__init__.py")
    .add_local_file(str(STUDIO / "services" / "api" / "app.py"), "/root/services/api/app.py")
)
study_image = with_source(modal.Image.debian_slim(python_version="3.11")
                          .pip_install("numpy<2", "scipy<1.14", "optuna==4.1.0"))
# the image of the Studio's verification worker (services/workers/studio_app.py)
cfd_image = with_source(
    modal.Image.from_registry("opencfd/openfoam-run:2112", add_python="3.11")
    .apt_install("libgl1", "libxrender1", "libxext6", "libsm6", "libglib2.0-0")
    .pip_install("numpy<2", "scipy<1.14", "vtk==9.3.1", "pyvista==0.44.2", "airfrans==0.1.5.1", "remotezip==0.12.3",
                 "optuna==4.1.0", "pyyaml"))

app = modal.App(APP)
state = modal.Volume.from_name("neuraflow-api-state", create_if_missing=True)
data = modal.Volume.from_name("neuraflow-studio-data")
secret = modal.Secret.from_name(APP, required_keys=["NEURAFLOW_API_PEPPER", "NEURAFLOW_ADMIN_TOKEN"])


@app.function(image=study_image, cpu=2.0, memory=2048, timeout=900, max_containers=3, scaledown_window=60)
def run_study(payload: dict) -> dict:
    from neuraflow.platform import worker
    return worker.run_study(payload)


@app.function(image=cfd_image, cpu=16.0, memory=16384, timeout=3 * 3600, volumes={"/data": data},
              max_containers=MAX_CHECKS_AT_ONCE)
def check_design(payload: dict) -> dict:
    from neuraflow.platform import worker
    data.reload()                      # a design solved while this container was busy with another
    return worker.check_design(payload, "/data/api_checks", data.commit)


@app.function(image=api_image, cpu=(0.125, 1.0), memory=(512, 1024), timeout=600, volumes={"/state": state},
              secrets=[secret], min_containers=0, max_containers=1, scaledown_window=180)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label=APP)
def api():
    from neuraflow.platform.jobs import ModalBackend
    from neuraflow.platform.store import SnapshotStore
    from services.api.app import create_app

    store = SnapshotStore("/tmp/neuraflow/api.db", "/state/api.db", state.commit)
    store.restore()
    return create_app(store.url, ModalBackend(APP, {"study": "run_study", "verify": "check_design"}),
                      os.environ["NEURAFLOW_ADMIN_TOKEN"], screening=("emulator",), service_cap_usd=SERVICE_CAP_USD,
                      studies_per_day=STUDIES_PER_DAY, rate_per_minute=REQUESTS_PER_MINUTE, origins=ORIGINS,
                      on_commit=store.save)
