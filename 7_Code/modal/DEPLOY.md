# The live GPU endpoint

**Already deployed and tested.** Nothing to do before the demo except warm it up.

```
https://shlokrikki--neuraflow-neuraflow-infer.modal.run
```

Workspace `shlokrikki`, app `neuraflow`, T4. The URL is already baked into
`NeuraFlow_Demo.html`, so the Live tab works the moment you open the file.

Dashboard: https://modal.com/apps/shlokrikki/main/deployed/neuraflow

## Verified on 2026-09-11

| check | result |
|---|---|
| device | `cuda` |
| forward pass | 245 to 297 ms |
| point cloud | 49,896 nodes, 401 on the wall |
| parameters | 3,275,844 |
| velocity at the wall | `0.000e+00 m/s` |
| Cp at stagnation | 0.88, correctly under 1 |
| Cp minimum | −1.97, normal for a 2412 at 6° |
| peak speed | 1.72 × free stream, consistent with that Cp |
| response size | about 50 kB |
| browser round trip | 9.6 s warm, 47 s cold |

## Before the meeting

Press **predict** once about a minute before you demo it. The container scales to
zero after five idle minutes, and a cold start is 20 to 45 seconds. Warm, it is
under a second end to end.

Re-check any time with:

```
modal run modal/neuraflow_service.py
```

It asserts wall velocity is exactly zero and fails loudly if the wrong weights
are mounted, rather than quietly showing a wrong field.

## If you ever need to redeploy

```
modal deploy modal/neuraflow_service.py
```

The weights already live in the `neuraflow-weights` volume. To replace them:

```
modal volume put --force neuraflow-weights modal/best.pt  /best.pt
modal volume put --force neuraflow-weights modal/norm.npy /norm.npy
```

On Windows set `PYTHONIOENCODING=utf-8` first, or the modal CLI crashes trying
to print a tick character to a cp1252 console.

## What it costs

`min_containers=0` with a five minute idle window, so it costs nothing while
idle. Modal's free tier is 30 dollars of credit a month with no card, far more
than a demo consumes.

## What this endpoint does and does not claim

It builds a point cloud around the requested aerofoil, runs the real trained
model on it, and returns the predicted flow field. That is a real forward pass
on a real GPU.

It deliberately returns **no lift or drag**. Every accuracy number in the demo
was measured on the benchmark's own OpenFOAM meshes; a cloud generated here is a
different point distribution, so coefficients from it are not covered by that
validation. The validated coefficients are in the Designs tab.

The colour scale is clipped at the half percentile. On a raw minimum to maximum
scale a single interpolation artefact near the wall reached 240 m/s against a
62 m/s free stream and washed the whole picture out. The true unclipped extremes
are still returned, in the `f0` to `f3` fields, so nothing is hidden.
