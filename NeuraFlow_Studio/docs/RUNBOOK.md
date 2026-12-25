# Runbook

Commands are run from the NeuraFlow_Studio folder. On Windows set these first, or the
Modal CLI crashes when it prints a tick character:

```
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
```

## Everyday commands

| Task | Command | Cost |
|---|---|---|
| Unit tests | `pytest -q` | free |
| Check the OpenFOAM image | `python -m modal run services/workers/cfd_app.py::probe` | under a cent |
| Reproduce benchmark cases (M0, with field comparison) | `python -m modal run --detach services/workers/cfd_app.py::reference_batch` | about $0.40 per case |
| Screen one design | `python -m modal run services/workers/studio_app.py::screen_one --digits "2 4 12" --reynolds 3e6 --aoa 4` | under a cent |
| Validate screening on AirfRANS test cases | `python -m modal run services/workers/studio_app.py::screen_validation --rows-json <phase 3 rows json> --n 20` | about $0.09 |
| Run a study | `python -m modal run --detach services/workers/studio_app.py::study --spec-json examples/study_max_ld_re3e6.json --verify` | about $0.30 screening plus $0.40 per verification |
| Verify chosen trials of a saved study | `python -m modal run services/workers/studio_app.py::verify_trials --study-json .runlogs/study_<name>.json --trials 12,40` | $0.40 per trial |
| Mesh quality of designs | `python -m modal run services/workers/studio_app.py::check_meshes --names "<case>,<case>"` | under a cent |
| Spend this month | `python -m modal billing summary` | free |

## Long jobs from an assistant or a script on Windows

Tool shells that time out kill their child processes. Start long Modal runs as a
detached process and poll the log:

```
powershell: Invoke-CimMethod Win32_Process Create -Arguments @{CommandLine='cmd.exe /c cd /d <folder> && ... > .runlogs\x.log 2>&1'}
```

`modal run --detach` keeps only the last triggered function alive if the local client
dies. Entrypoints that need several solves therefore hand them to one cloud function
(solve_many, run_study_job) that fans out, so a sleeping laptop stops nothing. Solves
checkpoint every 2,500 iterations and resume after pre emption; a solve whose
result.json is already on the volume returns it at once, so rerunning an entrypoint
after an interruption only pays for what is missing.

## Calibration

| Task | Command | Cost |
|---|---|---|
| Fit and validate a calibrator in the cloud | `python -m modal run services/workers/studio_app.py::fit_calibrator --version 1` | about $0.10, 10 min |
| Fold verified designs in (next version) | `... ::fit_calibrator --version 2 --extra .runlogs/study_a.json,.runlogs/study_b.json` | about $0.10 |
| Leave one out check of the feedback | `... ::active_calibration --studies .runlogs/study_a.json,.runlogs/study_b.json` | under $0.05 |
| Calibrated check of an old study | `... ::verify_trials --study-json <json> --trials <n,...> --calibrator transolver-noslip-v1.cal-v1` | free when solves are reused |
| Naive against chance picks on one pool | `python scripts/compare_decision_rules.py .runlogs/study_<name>.json --k 2` | free |
| Pre emption test (short, then at convergence) | `... ::smoke_checkpoint` and `... ::converged_check` | about $0.05 and $0.35 |

## Coefficient emulator (ADR 0008)

| Task | Command | Cost |
|---|---|---|
| Fetch the truth table (benchmark lift and drag, 1000 cases) | `python -m modal run services/workers/train_app.py::fetch --path truth/coefficients.json --out docs/results/evals/airfrans_truth.json` | free |
| Fit a new emulator version (splits checked, verified designs folded in) | `python scripts/fit_emulator.py --name airfrans-emulator-v2 --studies <study jsons with verifications>` | free, about 2 min on a laptop |
| A study screened by the emulator, locally | `python scripts/run_emulator_study.py --spec examples/study_min_cd_cl09_chance.json --evaluations 1000` | free, about 15 s |
| The same in the cloud | `python -m modal run --detach services/workers/studio_app.py::study --spec-json <spec> --screening emulator` | CPU minutes only |
| Verify its shortlist | `... studio_app.py::verify_trials --study-json .runlogs/study_<name>_emulator.json --trials a,b` | $0.40 per trial |
| Baseline table (emulator, boosted trees, field surrogate) | `python scripts/airfoil_parametric_baseline.py --surrogate docs/results/evals/eval_v1_best_rows.json` | free |

## Training the field surrogate (train_app.py)

| Task | Command | Cost |
|---|---|---|
| AirfRANS onto the volume, training cache, truth table (once) | `python -m modal run --detach services/workers/train_app.py::prepare` | about $0.30, 30 min |
| Torch tests in the training image | `python -m modal run services/workers/train_app.py::selftest` | under a cent |
| Evaluate a model on all 200 test meshes (v1 or a run) | `... train_app.py::evaluate --run v1` or `--run <name> --ckpt last` | about $0.10, 2 min |
| Measure a configuration before paying for it | `... train_app.py::smoke --config examples/train_wall.json` | about $0.05 |
| Train and evaluate | `python -m modal run --detach services/workers/train_app.py::train --config examples/train_wall.json` | about $1.70 per 100 epochs on an A10G |
| The fourth gate: a model against our CFD verified designs | `... train_app.py::evaluate_verified --run ft-wall-e100 --ckpt last` | about $0.05 |
| Gate table for several evaluations | `python scripts/compare_evals.py docs/results/evals/eval_v1_best.json .runlogs/eval_<run>_last.json` | free |
| Flow fields for the web app | `... train_app.py::export_fields --cases <study/case,...> --models v1:best,ft-wall-e100:last` | about $0.05 |
| Rebuild the web app's data | `python scripts/build_studio_web.py` | free |
| Weights for the pressure force loss (once; checks itself against the benchmark's own pressure drag) | `... train_app.py::force_weights` | about $0.05, 4 min |
| Train with the pressure force loss, and its control | `python -m modal run --detach services/workers/train_app.py::train --config examples/train_force.json` (control: `examples/train_force_control.json`) | about $0.80 per 40 epochs |
| Stop a run that goes wrong (use a new run name afterwards, or it resumes from its checkpoint) | `python -m modal app stop -y <app id from the log>` | free |
| Calibrator inputs for any field model version | `python scripts/calibration_inputs.py --rows docs/results/evals/eval_<run>_last_rows.json --verified docs/results/evals/verified_<run>_last.json --tag <tag>` | free |
| Fit that model's calibrator | `... studio_app.py::fit_calibrator --rows .runlogs/cal_rows_<tag>.json --extra .runlogs/cal_verified_<tag>.json --model transolver-noslip-<v>` | about $0.10, 4 min |
| Check the Studio pipeline reproduces a model's evaluation (before promoting it) | `... studio_app.py::screen_validation --rows-json .runlogs/cal_rows_<tag>.json --n 12` | about $0.10 |
| Gate a candidate against the production model and record the decision | `python scripts/gate_candidate.py --candidate <run> --version <v> --edge-label <label> --write` | free |
| Check every recorded promotion against the committed files | `python scripts/gate_candidate.py --check` | free |
| Promote a field model that passed | set `FIELD_MODEL` in services/workers/studio_app.py (weights under neuraflow-weights/<model>/) and rebuild the web app's data | free |
| Evaluate with the matched surface pass (the Studio's inference since 30 Oct) | `... train_app.py::evaluate --run <run> --ckpt <ckpt> --surf-points 32000` and `... ::evaluate_verified ... --surf-points 32000` | about $0.10 and $0.05 |
| Change the inference | `SURFACE_PASS` in services/workers/studio_app.py (points and draws; empty for the plain full mesh pass) | free |

## Studies from the web app

The New study page of web/studio/index.html runs a whole study in the browser with the emulator
(1000 designs in about 2 s) and shows the shortlist with its bounds. Download the study file, put it
in .runlogs, and verify its top two with CFD exactly as for any other study:

    python -m modal run services/workers/studio_app.py::verify_trials --study-json .runlogs/<file>.json --trials a,b

The file is in the format scripts/run_emulator_study.py writes, so the report and the web app treat
it like any other study.

Training runs in TF32: the v1 weights lose accuracy under bfloat16 (validation error 5.4 to 15.8
percent) and float16 (6.3 percent). A run checkpoints every epoch to runs/<name>/ck.pt and resumes
if Modal restarts it.

## The online API (services/api/modal_app.py)

https://shlokrikki--neuraflow-api.modal.run, online since 26 December 2026. `/docs` lists its routes. It screens with
the emulator only, and nothing runs (or costs anything) while nobody uses it.

| Task | Command | Cost |
|---|---|---|
| Put a new version online | `python -m modal deploy services/api/modal_app.py`, then `python scripts/api_admin.py smoke` | under $0.01 |
| A key for a person | `python scripts/api_admin.py user <name> --budget 2`; the key goes into `~/.neuraflow/api_key_<name>.txt` | free |
| Users, budgets, spend, key prefixes | `python scripts/api_admin.py list`, `python scripts/api_admin.py usage` | free |
| Another key, a new budget, a key switched off | `api_admin.py key <name>`, `api_admin.py budget <name> 1.5`, `api_admin.py revoke <prefix>` | free |
| Before a demo | `python scripts/api_admin.py rehearse --checks 2`: the New study page's own study, its two best designs solved with CFD and kept, so the page's check of them comes back within seconds | $0.52 the first time, then under $0.01 |
| Take it offline | `python -m modal app stop neuraflow-api`; the database stays on the volume neuraflow-api-state | free |

* Limits, all at the top of modal_app.py: $3 a month for the whole server, 50 studies a day for a user, 5,000 designs a
  study, 240 requests a minute from one address, two CFD solves at a time. A user's own monthly budget is set with the
  key. A check reserves $0.44 and is charged what it took ($0.26 for the first two).
* `api_admin.py init` made the server's two secrets once (the Modal secret neuraflow-api). It refuses to run again: a
  new pepper would switch off every key.
* The database is SQLite on the container's disk, copied to the volume after every request that changed it and read
  back at the start (ADR 0009). Never raise max_containers above 1.
* A person pastes their key on the New study page under "Run it on our server". Keys are never typed or stored by a
  script, and never go into the repository.

## 3D wing CFD (the check of the wing study's winner)

| Task | Command | Cost |
|---|---|---|
| One grid of the winning wing | `python -m modal run --detach services/workers/wing3d_app.py::run --level coarse` (then `medium`, `fine`; `smoke` is a quick trial) | about $0.25, $0.45 and $1.10 |
| Watch a run, or fetch a finished one | `python scripts/wing3d_status.py winner_fine --fetch`, then `--local .runlogs/wing3d_winner_fine` | free |
| Compare the grids with the strip method (order, perfect grid, uncertainty) | `python scripts/wing3d_cfd_compare.py` | free |

## Cars

| Task | Command | Cost |
|---|---|---|
| Parametric drag model v2 (needs the public GitHub files in .runlogs/drivaernet) | `python -m modal run services/workers/cars_app.py::parametric_v2` | about $0.10, 12 min |
| Bounds on the cars' total drag (from the stored predictions) | `python ../7_Code/cars3d/drag_bounds.py` | free |

## Known behaviours

* checkMesh flags "High aspect ratio cells" above 1000. Benchmark meshes for strongly
  cambered sections reach about 1250 because the first wall cell is 2 micrometres. This is
  classed "acceptable" (neuraflow.cfd.foam.mesh_quality) and such cases are solved, as the
  benchmark's generator did. Any other failed check is "bad" and the design is not shortlisted.
* The AirfRANS data server (data.isir.upmc.fr) sometimes refuses connections. Field
  comparisons against benchmark files are then skipped and reported; coefficients still are.
* The Hugging Face mirror of DrivAerNet is gated; the parametric table and the splits are
  public in the GitHub repository (github.com/Mohamedelrefaie/DrivAerNet).
* A cold surrogate container takes about 30 s to start; screening many designs at once
  queues on it. Warm calls take under a second.

## Where results go

* Modal volume neuraflow-studio-data: /references, /studies/<name>/ (progress.json,
  result.json, report.md, cfd/<case>/ with AirfRANS formatted fields and OpenFOAM logs).
* Local working folder: .runlogs/ (ignored by git). Jobs write their logs and raw outputs there.
* Kept for good: docs/results/ (write ups, studies, figures) and docs/results/evals/ (model
  evaluations, CFD verified evaluations, training histories, the AirfRANS truth table, smoke
  tests). When a run is worth keeping, copy its eval, verified and hist files into evals/.
* Model weights we keep: ../6_Models/transolver_noslip_v5/ (production since 1 December 2026: best.pt,
  norm.npy, train_config.json), with the earlier versions beside it, and ../7_Code/modal/best.pt (v1, used by the
  benchmark page's endpoint). They are also on the Modal volume neuraflow-weights.
* App screenshots: ../5_Figures/Studio_Figures/ (scripts/shoot_web.ps1 writes to .runlogs/shots).
