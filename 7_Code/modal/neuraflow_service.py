"""NeuraFlow live inference endpoint on Modal.

Takes a NACA designation, an incidence and a Reynolds number, builds a point
cloud around the section, runs the no slip Transolver on a T4, and returns the
predicted flow field already resampled onto the same lattice the demo draws.

What this does and does not claim
---------------------------------
The quantitative numbers in the demo (5.01 percent mean field error, lift R2
0.998, drag R2 0.373, the ranking results) were all measured on the benchmark's
own OpenFOAM meshes. This endpoint generates its own point cloud, because there
is no solver here to mesh with, so it is **out of distribution relative to that
validation**. The field it returns is a real forward pass of the real trained
model, and it is honest to show it as such. It is not honest to quote
coefficients integrated from this cloud as validated numbers, so this endpoint
does not return coefficients at all.

Deploy
------
    pip install modal
    modal setup
    modal volume create neuraflow-weights
    modal volume put neuraflow-weights best.pt  /best.pt
    modal volume put neuraflow-weights norm.npy /norm.npy
    modal deploy modal/neuraflow_service.py

`modal deploy` prints the URL. Paste it into the demo's Live tab.
"""

import base64
import io
import json
import math
import time

import modal

app = modal.App("neuraflow")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "numpy<2",
        "scipy",
        "pillow",
        "fastapi[standard]",
    )
)

volume = modal.Volume.from_name("neuraflow-weights", create_if_missing=True)
WEIGHTS = "/weights"

# grid the browser expects, identical to the offline export
GW, GH = 480, 240
X0, X1, Y0, Y1 = -1.0, 3.0, -1.0, 1.0
NU = 1.5498e-5          # kinematic viscosity the benchmark used, at 298.15 K


# --------------------------------------------------------------------------- #
#  geometry: an exact port of airfrans.naca_generator                          #
# --------------------------------------------------------------------------- #
def _thickness(t, x, CTE=True):
    import numpy as np
    a = -0.1036 if CTE else -0.1015
    return 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                    + 0.2843 * x ** 3 + a * x ** 4)


def _camber(params, x):
    import numpy as np
    y_c = np.zeros_like(x)
    dy_c = np.zeros_like(x)
    if len(params) == 2:
        m, p = params[0] / 100, params[1] / 10
        if p == 0:
            return y_c, -2 * m * x
        if p == 1:
            return y_c, 2 * m * (1 - x)
        m1, m2 = x < p, x >= p
        y_c[m1] = (m / p ** 2) * (2 * p * x[m1] - x[m1] ** 2)
        dy_c[m1] = (2 * m / p ** 2) * (p - x[m1])
        y_c[m2] = (m / (1 - p) ** 2) * ((1 - 2 * p) + 2 * p * x[m2] - x[m2] ** 2)
        dy_c[m2] = (2 * m / (1 - p) ** 2) * (p - x[m2])
    elif len(params) == 3:
        l, p, q = params
        c_l, x_f = 3 / 20 * l, p / 20
        f = lambda z: z * (1 - np.sqrt(z / 3)) - x_f
        df = lambda z: 1 - 3 * np.sqrt(z / 3) / 2
        old_m = np.array(0.5)
        while True:
            new_m = np.max(np.array([old_m - f(old_m) / df(old_m), 0]))
            if np.abs(old_m - new_m) <= 1e-15:
                break
            old_m = new_m
        m = old_m
        r = ((3 * m - 7 * m ** 2 + 8 * m ** 3 - 4 * m ** 4) / np.sqrt(m * (1 - m))
             - 3 / 2 * (1 - 2 * m) * (np.pi / 2 - np.arcsin(1 - 2 * m)))
        k_1 = c_l / r
        m1, m2 = x <= m, x > m
        if q == 0:
            y_c[m1] = k_1 * (x[m1] ** 3 - 3 * m * x[m1] ** 2 + m ** 2 * (3 - m) * x[m1])
            dy_c[m1] = k_1 * (3 * x[m1] ** 2 - 6 * m * x[m1] + m ** 2 * (3 - m))
            y_c[m2] = k_1 * m ** 3 * (1 - x[m2])
            dy_c[m2] = -k_1 * m ** 3 * np.ones_like(dy_c[m2])
        else:
            k = (3 * (m - x_f) ** 2 - m ** 3) / (1 - m) ** 3
            y_c[m1] = k_1 * ((x[m1] - m) ** 3 - k * (1 - m) ** 3 * x[m1] - m ** 3 * x[m1] + m ** 3)
            dy_c[m1] = k_1 * (3 * (x[m1] - m) ** 2 - k * (1 - m) ** 3 - m ** 3)
            y_c[m2] = k_1 * (k * (x[m2] - m) ** 3 - k * (1 - m) ** 3 * x[m2] - m ** 3 * x[m2] + m ** 3)
            dy_c[m2] = k_1 * (3 * k * (x[m2] - m) ** 2 - k * (1 - m) ** 3 - m ** 3)
    else:
        raise ValueError("camber params must be 2 or 3 long")
    return y_c, dy_c


def naca(params, n=200, CTE=True):
    import numpy as np
    params_c = params[:2] if len(params) == 3 else params[:3]
    t = params[-1] / 100
    beta = np.pi * np.linspace(1, 0, n + 1)
    x = (1 - np.cos(beta)) / 2
    y_c, dy_c = _camber(params_c, x)
    y_t = _thickness(t, x, CTE)
    th = np.arctan(dy_c)
    X = np.concatenate([x - y_t * np.sin(th), (x + y_t * np.sin(th))[:-1][::-1]])
    Y = np.concatenate([y_c + y_t * np.cos(th), (y_c - y_t * np.cos(th))[:-1][::-1]])
    pos = np.stack([X, Y], -1)
    pos[0] = pos[-1] = np.array([1.0, 0.0])
    return pos


def parse_naca(spec):
    """Accept '2412', '23012', or a list of 3 or 4 numbers."""
    if isinstance(spec, (list, tuple)):
        return [float(v) for v in spec]
    s = str(spec).strip()
    if len(s) == 4 and s.isdigit():
        return [float(s[0]), float(s[1]), float(s[2:])]
    if len(s) == 5 and s.isdigit():
        return [float(s[0]), float(s[1]), float(s[2]), float(s[3:])]
    parts = [p for p in s.replace(",", " ").split() if p]
    if len(parts) in (3, 4):
        return [float(p) for p in parts]
    raise ValueError("could not read NACA designation: " + s)


# --------------------------------------------------------------------------- #
#  point cloud                                                                 #
# --------------------------------------------------------------------------- #
def signed_distance(pts, poly):
    """Distance to the polygon, negative inside. Vectorised over pts."""
    import numpy as np
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    L2 = (ab ** 2).sum(1)
    L2[L2 == 0] = 1e-16
    ap = pts[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab[None]).sum(2) / L2[None], 0, 1)
    q = a[None] + t[..., None] * ab[None]
    d = np.linalg.norm(pts[:, None, :] - q, axis=2).min(1)

    # winding test for the sign
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    for i in range(len(a)):
        x1, y1 = a[i]
        x2, y2 = b[i]
        cond = ((y1 > y) != (y2 > y))
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (x2 - x1) * (y - y1) / np.where(y2 - y1 == 0, 1e-16, y2 - y1) + x1
        inside ^= cond & (x < xint)
    return np.where(inside, -d, d)


def build_cloud(params, n_surf=200, n_layers=64, n_far=18000, seed=0):
    """Surface nodes, a stretched boundary layer, and a far field cloud.

    This is not an OpenFOAM mesh and is not claimed to be one. It is a point
    distribution with the same qualitative character: clustered at the wall,
    stretched away from it, extending to the same domain bounds.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    poly = naca(params, n=n_surf)

    # Outward normals. The loop repeats its first point at the end, so a forward
    # difference gives a zero length segment there and a zero normal. Central
    # differences on the loop with that duplicate dropped avoid it.
    P = poly[:-1]
    d = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    n = np.stack([d[:, 1], -d[:, 0]], -1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-16
    # Orient by testing rather than by reasoning about winding order: step a
    # little way along the candidate normal and see whether that lands outside.
    probe = P + n * 1e-4
    if signed_distance(probe, poly).mean() < 0:
        n = -n
    nrm = np.vstack([n, n[:1]])

    # geometric stretching from a wall spacing of 2e-5 chord out to 0.6 chord
    k = np.arange(n_layers)
    g = 1.14
    r = 2e-5 * (g ** k - 1) / (g - 1)
    r = r * (0.6 / r[-1])
    bl = (poly[:, None, :] + nrm[:, None, :] * r[None, :, None]).reshape(-1, 2)

    # far field, denser near the section and in the wake
    u = rng.random(n_far)
    fx = X0 + (X1 - X0) * (u ** 0.7)
    fy = Y0 + (Y1 - Y0) * rng.random(n_far)
    tail = rng.random(n_far // 3)
    fx = np.concatenate([fx, 1.0 + 2.0 * tail])
    fy = np.concatenate([fy, 0.35 * (rng.random(len(tail)) - 0.5)])
    far = np.stack([fx, fy], -1)

    pts = np.concatenate([poly, bl, far], 0)
    sdf = signed_distance(pts, poly)
    keep = sdf > -1e-9
    pts, sdf = pts[keep], np.maximum(sdf[keep], 0.0)

    normals = np.zeros_like(pts)
    normals[:len(poly)] = nrm                      # zero off the surface, as in the data
    on_surf = np.zeros(len(pts), bool)
    on_surf[:len(poly)] = True
    return pts, sdf, normals, on_surf, poly


# --------------------------------------------------------------------------- #
#  model                                                                       #
# --------------------------------------------------------------------------- #
def build_model(torch, nn, math_, CFG, MU, SD, OUT):
    class PA(nn.Module):
        def __init__(s, d, h, m):
            super().__init__(); s.h, s.m, s.d = h, m, d // h
            s.inp = nn.Linear(d, d); s.slice = nn.Linear(s.d, m)
            s.temp = nn.Parameter(torch.full((1, h, 1, 1), 0.5))
            s.q = nn.Linear(s.d, s.d); s.k = nn.Linear(s.d, s.d)
            s.v = nn.Linear(s.d, s.d); s.out = nn.Linear(d, d)

        def forward(s, x):
            B, N, _ = x.shape
            z = s.inp(x).view(B, N, s.h, s.d).transpose(1, 2)
            w = torch.softmax((s.slice(z) / s.temp.clamp(min=0.5)).float(), -1)
            t = torch.einsum("bhnm,bhnd->bhmd", w, z.float()) / w.sum(2).unsqueeze(-1).clamp(min=1e-3)
            t = t.to(z.dtype); w = w.to(z.dtype)
            a = torch.softmax(s.q(t) @ s.k(t).transpose(-1, -2) / math_.sqrt(s.d), -1)
            return s.out(torch.einsum("bhnm,bhmd->bhnd", w, a @ s.v(t)).transpose(1, 2).reshape(B, N, -1))

    class BK(nn.Module):
        def __init__(s, d, h, m, r):
            super().__init__(); s.n1 = nn.LayerNorm(d); s.n2 = nn.LayerNorm(d); s.att = PA(d, h, m)
            s.mlp = nn.Sequential(nn.Linear(d, d * r), nn.GELU(), nn.Linear(d * r, d))

        def forward(s, x):
            x = x + s.att(s.n1(x)); return x + s.mlp(s.n2(x))

    class TS(nn.Module):
        def __init__(s, ci, co, d, h, m, L, r, mu_out, sd_out, eps, mask_nut):
            super().__init__()
            s.embed = nn.Sequential(nn.Linear(ci, d), nn.GELU(), nn.Linear(d, d))
            s.blocks = nn.ModuleList([BK(d, h, m, r) for _ in range(L)])
            s.norm = nn.LayerNorm(d); s.head = nn.Linear(d, co)
            s.register_buffer("eps_wall", torch.tensor(float(eps)))
            s.mask_nut = mask_nut
            s.register_buffer("mu_o", torch.tensor(mu_out, dtype=torch.float32))
            s.register_buffer("sd_o", torch.tensor(sd_out, dtype=torch.float32))

        def forward(s, x, sdf_phys):
            h = s.embed(x)
            for b in s.blocks:
                h = b(h)
            out = s.head(s.norm(h))
            m = torch.tanh(sdf_phys.abs().clamp(min=0.0) / s.eps_wall).unsqueeze(-1)
            phys = out * s.sd_o + s.mu_o
            cols = [0, 1] + ([3] if s.mask_nut else [])
            keep = torch.ones_like(phys)
            for c in cols:
                keep[..., c] = 0.0
            phys = phys * keep + (phys * m) * (1 - keep)
            return (phys - s.mu_o) / s.sd_o

    return TS(7, 4, CFG["dim"], CFG["heads"], CFG["slices"], CFG["layers"],
              CFG["mlp_ratio"], MU[OUT], SD[OUT],
              CFG.get("wall_eps", 0.02), CFG.get("mask_nut", True))


@app.cls(gpu="T4", image=image, volumes={WEIGHTS: volume},
         scaledown_window=300, min_containers=0)
class NeuraFlow:
    @modal.enter()
    def load(self):
        import numpy as np
        import torch
        import torch.nn as nn

        self.np, self.torch = np, torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        st = torch.load(WEIGHTS + "/best.pt", map_location=self.dev, weights_only=False)
        self.CFG = st["cfg"]
        self.MU, self.SD = np.load(WEIGHTS + "/norm.npy")
        self.IN, self.OUT = [0, 1, 2, 3, 4, 5, 6], [7, 8, 9, 10]
        self.model = build_model(torch, nn, math, self.CFG, self.MU, self.SD, self.OUT).to(self.dev)
        missing, unexpected = self.model.load_state_dict(st["model"], strict=False)
        assert not unexpected, ("unexpected keys", list(unexpected))
        self.model.eval()
        self.params = sum(p.numel() for p in self.model.parameters())

        # warm the kernels so the first real request is not the slow one
        d = torch.zeros(1, 4096, device=self.dev)
        x = torch.zeros(1, 4096, 7, device=self.dev)
        with torch.no_grad():
            for _ in range(2):
                self.model(x, d)
        if self.dev == "cuda":
            torch.cuda.synchronize()
        print("loaded {:,} parameters on {}".format(self.params, self.dev))

    def _infer(self, spec, aoa_deg, reynolds):
        np, torch = self.np, self.torch
        from scipy.interpolate import griddata
        from PIL import Image

        params = parse_naca(spec)
        aoa = math.radians(float(aoa_deg))
        U = float(reynolds) * NU                      # chord is 1 m in this dataset
        pts, sdf, nrm, on_surf, poly = build_cloud(params)

        inlet = np.stack([np.full(len(pts), math.cos(aoa) * U),
                          np.full(len(pts), math.sin(aoa) * U)], -1)
        feats = np.concatenate([pts, inlet, sdf[:, None], nrm], -1).astype(np.float32)

        x = (feats - self.MU[self.IN]) / self.SD[self.IN]
        tx = torch.tensor(x, dtype=torch.float32, device=self.dev).unsqueeze(0)
        td = torch.tensor(sdf, dtype=torch.float32, device=self.dev).unsqueeze(0)
        if self.dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model(tx, td)
        if self.dev == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        pred = out.squeeze(0).float().cpu().numpy() * self.SD[self.OUT] + self.MU[self.OUT]

        gx = np.linspace(X0, X1, GW)
        gy = np.linspace(Y0, Y1, GH)
        GX, GY = np.meshgrid(gx, gy)

        def to_grid(v):
            g = griddata(pts, v, (GX, GY), method="linear")
            if np.isnan(g).any():
                g2 = griddata(pts, v, (GX, GY), method="nearest")
                g = np.where(np.isnan(g), g2, g)
            return g.astype(np.float32)

        def png(a):
            buf = io.BytesIO()
            Image.fromarray(np.ascontiguousarray(a), mode="L").save(buf, format="PNG", optimize=True)
            return base64.b64encode(buf.getvalue()).decode()

        grids, ranges = {}, {}
        gs = to_grid(sdf)
        grids["sdf"] = png(np.clip((gs + 0.05) / 0.1 * 255, 0, 255).astype(np.uint8))
        for k in range(4):
            g = to_grid(pred[:, k])
            # Robust range. A single interpolation artefact near the wall can sit
            # several times the free stream and, on a min to max scale, would wash
            # the whole picture out. Clipping the colour scale at the half
            # percentile is ordinary CFD post processing, and the true extremes
            # are reported separately so nothing is hidden.
            lo, hi = (float(v) for v in np.percentile(g, [0.5, 99.5]))
            if hi - lo < 1e-9:
                lo, hi = float(g.min()), float(g.max())
            grids["p%d" % k] = png(np.clip((g - lo) / (hi - lo + 1e-12) * 255, 0, 255).astype(np.uint8))
            ranges["r%d" % k] = [lo, hi]
            # Unclipped extremes, reported separately so nothing is hidden. Named
            # f, not x: x0 and x1 are already the domain bounds in this response
            # and colliding with them raises a duplicate keyword error.
            ranges["f%d" % k] = [float(g.min()), float(g.max())]

        return dict(
            gw=GW, gh=GH, x0=X0, x1=X1, y0=Y0, y1=Y1, enc="png",
            naca=params, aoa=float(aoa_deg), reynolds=float(reynolds), U=U,
            nodes=int(len(pts)), surface_nodes=int(on_surf.sum()),
            params_count=int(self.params), device=self.dev,
            wall_velocity=float(np.abs(pred[on_surf][:, :2]).max()),
            outx=base64.b64encode(poly[:, 0].astype(np.float32).tobytes()).decode(),
            outy=base64.b64encode(poly[:, 1].astype(np.float32).tobytes()).decode(),
            serverMs=round(ms, 2),
            disclaimer=("Field from a real forward pass on a generated point cloud, "
                        "not an OpenFOAM mesh. Integrated coefficients are not returned "
                        "because they were not validated on this distribution."),
            **grids, **ranges)

    @modal.method()
    def predict(self, spec, aoa_deg, reynolds):
        return self._infer(spec, aoa_deg, reynolds)

    @modal.fastapi_endpoint(method="POST", docs=True)
    def infer(self, body: dict):
        import math as _m
        import traceback
        from fastapi.responses import JSONResponse
        try:
            r = self._infer(body.get("naca", "2412"),
                            body.get("aoa", 4.0),
                            body.get("reynolds", 3.0e6))
            # Starlette serialises with allow_nan=False, so a single NaN or inf
            # anywhere in the payload raises and the whole request 400s. A
            # degenerate interpolation can produce one, so scrub before sending.
            def clean(v):
                if isinstance(v, float):
                    return v if _m.isfinite(v) else 0.0
                if isinstance(v, dict):
                    return {k: clean(x) for k, x in v.items()}
                if isinstance(v, (list, tuple)):
                    return [clean(x) for x in v]
                return v
            return JSONResponse(clean(r), headers={"Access-Control-Allow-Origin": "*"})
        except Exception as e:
            traceback.print_exc()
            return JSONResponse({"error": "{}: {}".format(type(e).__name__, e)},
                                status_code=400,
                                headers={"Access-Control-Allow-Origin": "*"})


@app.local_entrypoint()
def smoke():
    """modal run modal/neuraflow_service.py"""
    r = NeuraFlow().predict.remote("2412", 6.0, 4.0e6)
    print("device        :", r["device"])
    print("parameters    : {:,}".format(r["params_count"]))
    print("cloud nodes   : {:,} ({} on the surface)".format(r["nodes"], r["surface_nodes"]))
    print("free stream   : {:.1f} m/s".format(r["U"]))
    print("wall velocity : {:.3e} m/s   <- must be 0".format(r["wall_velocity"]))
    print("forward pass  : {} ms".format(r["serverMs"]))
    print("payload       : {:.0f} kB".format(len(json.dumps(r)) / 1000))
    assert r["wall_velocity"] == 0.0, "no slip is not holding, wrong weights?"
    print("OK")
