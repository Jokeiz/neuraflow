# NeuraFlow: Real-Time Neural PDE Simulation in the Browser

Capstone project, B.Sc. Computer Science (online), BITS Pilani, 2026 to 2027.
Team: Shlok Pathak, Amirah Almashharawi, Hafsa Harmain, Umna Resham. Supervisor: Dr. Vamsi Bandi.

**Live:** https://neuraflow-studio.vercel.app (the lab) and https://neuraflow-studio.vercel.app/studio/ (NeuraFlow
Studio).
The lab needs a browser with WebGPU, such as a recent Chrome or Edge.

## What it is

NeuraFlow has two parts.

**The live lab** solves the heat, wave and incompressible flow equations on the GPU inside the browser (WebGPU
compute shaders) and runs neural operators next to them (Fourier neural operators in ONNX Runtime Web). The A | B
view shows the solver and the network side by side, with the difference between them.

**NeuraFlow Studio** is an aerodynamic design loop. A field model (a Transolver trained on the AirfRANS benchmark,
now in its fifth version) predicts the whole flow around an aerofoil in under a second. An optimiser searches
thousands of designs with it, OpenFOAM checks the best few with full CFD, and the checked designs feed a calibrator
that puts error bounds on every prediction. The Studio also predicts the drag of 3D cars (DrivAerNet++), with
bounds, and of finite wings built from our checked sections. A new field model replaces the old one only when it
passes four gates, and the decision is recomputed from the result files by a script.

## How it is hosted

| Part | Where | Notes |
|---|---|---|
| Lab and Studio pages | Vercel | static files, rebuilt from this repository on every push (vercel.json, vercel_build.sh) |
| Studies API | Modal | NeuraFlow_Studio/services/api, https://shlokrikki--neuraflow-api.modal.run/docs; needs a key from the team |
| CFD, training and scoring | Modal | jobs in NeuraFlow_Studio/services/workers, started with the Modal CLI |
| GPU inference endpoint of the benchmark page | Modal | 7_Code/modal/neuraflow_service.py |
| Heavy training runs | Kaggle | notebooks in 4_Notebooks |

## Repository map

| Folder | Contents |
|---|---|
| NeuraFlow_App | the live lab (index.html), the AirfRANS benchmark page, and the heat, wave and fluid networks the lab loads |
| NeuraFlow_Studio | the Studio: Python package (src), Modal workers (services), scripts, tests, the web app (web) and the results data (docs/results) |
| 7_Code | lab sources and checks (original_webgpu_lab, app, fluid, lab_validation), the Modal web app and endpoint (modal), 3D cars (cars3d), Blender renders (render3d), speed study (speed) |
| 4_Notebooks | Kaggle and Colab notebooks used for training and checks |
| 6_Models | weights of the current field model (transolver_noslip_v5) |

## The API

With a key, the Studio's New study page runs a study on our server and has its best designs solved with OpenFOAM. The
same routes are open to any program:

```
curl -H "Authorization: Bearer nfs_..." https://shlokrikki--neuraflow-api.modal.run/v1/me
```

Keys are given out by the team; there is no sign up. Every user has a monthly budget and the whole server stops at $3 a
month. The routes are listed at `/docs`, and `NeuraFlow_Studio/docs/RUNBOOK.md` shows how to run a server of your own.

## Run it locally

Lab: `python -m http.server 8090 --directory NeuraFlow_App`, then open http://localhost:8090 (browsers will not
load the networks from a file:// page).

Studio pages: `python -m http.server 8091 --directory NeuraFlow_Studio/web`, then open
http://localhost:8091/studio/.

Studio code and tests:

```
cd NeuraFlow_Studio
pip install -e ".[api,optimize,cars,dev]"
pytest -q
python scripts/gate_candidate.py --check
```

The first command after the install runs the automated tests, the second recomputes every recorded model promotion
from the result files. Tests that need PyTorch or VTK are skipped when those packages are missing.

Cloud jobs need a Modal account; the commands are in NeuraFlow_Studio/docs/RUNBOOK.md. On Windows set
`PYTHONIOENCODING=utf-8` and `PYTHONUTF8=1` first.

## Results at a glance (26 December 2026)

| | Result |
|---|---|
| Field model v5, 200 AirfRANS test meshes | field error 1.21 percent, drag rank correlation 0.971 |
| Field model v5, 39 designs checked with our own CFD | mean drag error 2.96 percent |
| The wing our study chose, in 3D CFD on three grids (1.2, 2.3 and 4.6 million cells) | lift within 1 percent of the Studio's method; drag 15.4, 11.6 and 9.4 percent higher, 6.8 percent on a perfect grid (uncertainty 3 percent) |
| First designs verified through the online API (two) | the emulator's drag within 0.1 percent of CFD, all bounds held; 17 and 18 minutes and $0.26 each |
| Car total drag, 150 unseen DrivAerNet++ cars | within 2.5 percent on average |
| 90 percent bounds on car total drag | 7.24 percent either side; held for 90.1 percent of the cars kept aside |
| Lab heat and wave networks against their solvers, held out fields | within 0.001 and 0.05 percent |
| Lab fluid network design, public FNO Navier Stokes benchmark | test error 0.0052 (published FNO 2D: 0.0128) |

The numbers come from the JSON files in NeuraFlow_Studio/docs/results (evals and wings3d).

## Data and licences

See NOTICE.md. AirfRANS is under ODbL 1.0. DrivAerNet++ is under CC BY NC 4.0, so the car geometries and car
results in the Studio are for non commercial research and teaching only. The team will add a licence for the code.
