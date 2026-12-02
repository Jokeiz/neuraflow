"""Publish the NeuraFlow application at a public HTTPS address.

Serves the NeuraFlow_App folder as static files: index.html (the live lab),
benchmark.html (the AirfRANS validation module) and the two ONNX models the lab
loads. HTTPS matters here, because browsers only expose WebGPU to secure pages.

Since 2 November 2026 it also serves the NeuraFlow Studio web app at /studio/
(NeuraFlow_Studio/web/studio, with the shared design system at /design/): the
design studies, the flow fields, the 3D cars and the 3D viewer, all static.

Runs on a small CPU container that scales to zero after five idle minutes, in
the same Modal workspace as the GPU inference endpoint.

Deploy (Windows: set PYTHONIOENCODING=utf-8 first):
    python -m modal deploy 7_Code/modal/neuraflow_web.py

Address after deploy (the label keeps it short; Modal always puts the workspace
name first on its free domain):
    https://shlokrikki--neuraflow.modal.run
"""
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.normpath(os.path.join(HERE, "..", "..", "NeuraFlow_App"))
STUDIO_WEB = os.path.normpath(os.path.join(HERE, "..", "..", "NeuraFlow_Studio", "web"))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi[standard]")
    .add_local_dir(SITE, remote_path="/site")
    .add_local_dir(os.path.join(STUDIO_WEB, "studio"), remote_path="/studio")
    .add_local_dir(os.path.join(STUDIO_WEB, "design"), remote_path="/design")
)

app = modal.App("neuraflow-web", image=image)


@app.function(min_containers=0, scaledown_window=300, cpu=1.0, memory=512)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label="neuraflow")
def site():
    from fastapi import FastAPI
    from fastapi.responses import RedirectResponse
    from fastapi.staticfiles import StaticFiles

    web = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @web.middleware("http")
    async def revalidate(request, call_next):
        # pages, and scripts that carry no build stamp, must be checked with the server on every visit
        # (16 November 2026: a browser kept showing the 2 November page after the v4 deploy); the
        # server answers 304 from the ETag when nothing changed, so this costs one small request
        response = await call_next(request)
        path, query = request.url.path, request.url.query
        if path.endswith(("/", ".html")) or (path.endswith(".js") and "v=" not in query):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @web.get("/studio", include_in_schema=False)
    def studio_root():
        # the Studio loads its scripts with relative paths, so it must be opened as /studio/
        return RedirectResponse("/studio/")

    web.mount("/studio", StaticFiles(directory="/studio", html=True), name="studio")
    web.mount("/design", StaticFiles(directory="/design"), name="design")
    web.mount("/", StaticFiles(directory="/site", html=True), name="site")
    return web
