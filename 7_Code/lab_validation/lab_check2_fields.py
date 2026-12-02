"""Lab check 2, the shared part: the lab's heat and wave schemes, their exact solutions, the field families used for
training and testing, and the scores. Pure NumPy, so the same file scores the deployed networks on a laptop
(lab_check2_old_networks.py) and the retrained ones on Kaggle (the notebook embeds this file unchanged).

Both networks work on a 64 x 64 periodic grid and jump K = 8 steps:
  heat  u <- u + AH * lap(u), AH = alpha dt = 0.5 * 0.05 = 0.025 (the deployed fno_heat.onnx was trained on this)
  wave  leapfrog from rest, u_next = (2u - u_prev + CDT^2 lap(u)) (1 - DAMP), CDT = c dt = 0.9 * 0.04, DAMP = 0.001
Exact references: the continuous heat equation (alpha t = 0.2 grid units) and the continuous wave equation released
from rest (c t = 0.288 grid units, no damping), both solved exactly in Fourier space.
"""
import math

import numpy as np

N, K = 64, 8
AH = 0.5 * 0.05
CDT, DAMP = 0.9 * 0.04, 0.001

_k = np.fft.fftfreq(N, 1.0 / N)
KX, KY = np.meshgrid(_k, _k)                       # KX varies along columns (x), KY along rows (y)
KAPPA2 = (2 * np.pi / N) ** 2 * (KX ** 2 + KY ** 2)
GX, GY = np.meshgrid(np.arange(N, dtype=np.float64), np.arange(N, dtype=np.float64))
TH = 2 * np.pi * np.arange(N) / N
TX, TY = np.meshgrid(TH, TH)


# ============================================================================ schemes and exact solutions
def lap(u):
    """Periodic 5 point Laplacian over the last two axes."""
    return (np.roll(u, 1, -1) + np.roll(u, -1, -1) + np.roll(u, 1, -2) + np.roll(u, -1, -2) - 4 * u)


def heat_steps(u, n=K):
    for _ in range(n):
        u = u + AH * lap(u)
    return u


def wave_from_rest(u0, n=K):
    u, up = u0.copy(), u0.copy()
    for _ in range(n):
        un = (2 * u - up + CDT ** 2 * lap(u)) * (1 - DAMP)
        up, u = u, un
    return u


def heat_exact(u0, t=AH * K):
    return np.real(np.fft.ifft2(np.fft.fft2(u0) * np.exp(-KAPPA2 * t)))


def wave_exact(u0, ct=CDT * K):
    return np.real(np.fft.ifft2(np.fft.fft2(u0) * np.cos(np.sqrt(KAPPA2) * ct)))


SOLVER = {"heat": heat_steps, "wave": wave_from_rest}
EXACT = {"heat": heat_exact, "wave": wave_exact}


# ============================================================================ field families
def _pd2(cx, cy):
    """Squared periodic distance of every cell to (cx, cy)."""
    dx = (GX - cx + N / 2) % N - N / 2
    dy = (GY - cy + N / 2) % N - N / 2
    return dx * dx + dy * dy


def f_gauss(rng):
    s = rng.uniform(0.02, 0.20) * N
    return np.exp(-_pd2(*rng.uniform(0, N, 2)) / (2 * s * s))


def f_disc(rng):
    r = rng.uniform(0.03, 0.20) * N
    return (_pd2(*rng.uniform(0, N, 2)) < r * r).astype(np.float64)


def f_brush(rng):
    r = rng.uniform(0.03, 0.30) * N
    d2 = _pd2(*rng.uniform(0, N, 2))
    return np.where(d2 < r * r, 1 - d2 / (r * r), 0.0)


def f_box(rng):
    w, h = rng.uniform(0.03, 0.40, 2) * N
    cx, cy = rng.uniform(0, N, 2)
    dx = np.abs((GX - cx + N / 2) % N - N / 2)
    dy = np.abs((GY - cy + N / 2) % N - N / 2)
    return ((dx < w / 2) & (dy < h / 2)).astype(np.float64)


def f_modes(rng, kmax=10):
    u = np.zeros((N, N))
    for _ in range(rng.integers(1, 6)):
        kx, ky = rng.integers(0, kmax + 1, 2)
        if kx == 0 and ky == 0:
            kx = 1
        u += (rng.uniform(0.2, 1.0) * rng.choice([-1.0, 1.0]) * np.cos(kx * TX + rng.uniform(0, 2 * np.pi))
              * np.cos(ky * TY + rng.uniform(0, 2 * np.pi)))
    return u / max(1e-9, np.abs(u).max())


def f_grf(rng):
    a = rng.uniform(2.0, 4.0)
    spec = (1.0 + KX ** 2 + KY ** 2) ** (-a / 2)
    z = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * spec))
    return z / max(1e-9, np.abs(z).max())


SHAPES = (f_gauss, f_disc, f_brush, f_box)


def random_field(rng, offset_p=0.3):
    """One training field: shapes of either sign, Fourier modes, a random smooth field or a mixture, at an overall
    amplitude between 0.1 and 2, sometimes on a constant offset."""
    kind = rng.integers(0, 4)
    u = np.zeros((N, N))
    if kind in (0, 3):
        for _ in range(rng.integers(1, 5)):
            u += rng.uniform(0.2, 1.0) * (1.0 if rng.random() < 0.65 else -1.0) * SHAPES[rng.integers(0, 4)](rng)
    if kind in (1, 3):
        u += rng.uniform(0.2, 1.0) * f_modes(rng)
    if kind == 2:
        u += f_grf(rng)
    u *= math.exp(rng.uniform(math.log(0.1), math.log(2.0)))
    if rng.random() < offset_p:
        u += rng.uniform(-0.5, 1.0)
    return u


def old_heat_field(rng):
    """The training form of the deployed heat network (train_fno_colab.ipynb, make_heat)."""
    u = np.zeros((N, N))
    xs = np.linspace(0, 2 * np.pi, N, endpoint=False)
    xv, yv = np.meshgrid(xs, xs)
    for _ in range(rng.integers(2, 6)):
        kx, ky = rng.integers(1, 6), rng.integers(1, 6)
        phi, amp = rng.uniform(0, 2 * np.pi), rng.uniform(0.2, 1.0)
        u += amp * np.sin(kx * xv + phi) * np.cos(ky * yv + phi)
    return u


def old_wave_field(rng):
    """The training form of the deployed wave network (train_fno_colab.ipynb, make_wave)."""
    u = np.zeros((N, N))
    for _ in range(rng.integers(1, 4)):
        cx, cy = rng.uniform(0.2, 0.8, 2)
        sig = rng.uniform(0.03, 0.10) * N
        u += rng.uniform(0.3, 1.0) * np.exp(-((GX - cx * N) ** 2 + (GY - cy * N) ** 2) / (2 * sig * sig))
    return u


def page_presets():
    """The lab page's own starting fields (NeuraFlow_App/index.html, applyPreset, and the brush), drawn on its 128 grid
    exactly as the page does and reduced to 64 x 64 the way biResample does for a factor of two (2 x 2 means)."""
    W = 128
    i = np.arange(W, dtype=np.float64)
    I, J = np.meshgrid(i, i)
    d2 = (I - W * 0.5) ** 2 + (J - W * 0.5) ** 2
    s_g, r_h, s_p = W * 0.12, W * 0.08, W * 0.04
    rb2 = (I - 0.3 * W) ** 2 + (J - 0.6 * W) ** 2
    out = {"heat gaussian (page default)": np.exp(-d2 / (2 * s_g * s_g)),
           "heat hot spot": (d2 < r_h * r_h).astype(np.float64),
           "wave pulse (page default)": np.exp(-d2 / (2 * s_p * s_p)),
           "brush stroke (radius 12)": np.where(rb2 < 144.0, 1 - rb2 / 144.0, 0.0)}
    return {k: v.reshape(N, 2, N, 2).mean(axis=(1, 3)) for k, v in out.items()}


def standing_modes(eq):
    """The single modes of Lab check 1 (lab_exact_checks.py), same seeds and phases."""
    xs = np.linspace(0, 2 * np.pi, N, endpoint=False)
    xv, yv = np.meshgrid(xs, xs)
    if eq == "heat":
        rng = np.random.default_rng(7)
        cases = [(kx, ky) for kx in (1, 3, 5) for ky in (1, 3, 5)]
    else:
        rng = np.random.default_rng(11)
        cases = [(1, 1), (2, 2), (3, 1), (4, 4), (5, 3), (6, 2)]
    fields = []
    for kx, ky in cases:
        phi = rng.uniform(0, 2 * np.pi)
        fields.append(0.6 * np.sin(kx * xv + phi) * np.cos(ky * yv + phi))
    return np.stack(fields)


def test_sets(n=24, seed=20261127):
    """Held out test fields, the same for both equations and for every network."""
    rng = np.random.default_rng(seed)

    def many(fn):
        return np.stack([fn() for _ in range(n)])

    def shapes_of(fn, signed=True):
        def one():
            u = np.zeros((N, N))
            for _ in range(rng.integers(1, 4)):
                sgn = (1.0 if rng.random() < 0.5 else -1.0) if signed else 1.0
                u += sgn * rng.uniform(0.3, 1.0) * fn(rng)
            return u
        return one

    sets = {
        "gaussian bumps, either sign": many(shapes_of(f_gauss)),
        "hot spots (sharp discs)": many(shapes_of(f_disc)),
        "brush strokes": many(shapes_of(f_brush)),
        "boxes": many(shapes_of(f_box)),
        "Fourier modes, free phases": many(lambda: f_modes(rng)),
        "random smooth fields": many(lambda: f_grf(rng)),
        "mixtures on an offset": many(lambda: random_field(rng, offset_p=1.0)),
        "old heat training form": many(lambda: old_heat_field(rng)),
        "old wave training form": many(lambda: old_wave_field(rng)),
    }
    pp = page_presets()
    sets["page presets"] = np.stack(list(pp.values()))
    return sets, list(pp.keys())


def checksum(sets):
    return float(sum(float(np.abs(v).sum()) for v in sets.values()))


# ============================================================================ scores
def rel(a, b):
    return float(np.linalg.norm(a - b) / max(1e-12, np.linalg.norm(b)))


def score(eq, predict, fields):
    """predict maps [n, N, N] float32 to [n, N, N]. Returns per field errors against the solver and the exact
    solution, the solver's own error against the exact solution, and the true change over the horizon (the error of
    simply repeating the input)."""
    pred = np.asarray(predict(fields.astype(np.float32)), dtype=np.float64)
    rows = []
    for f, p in zip(fields, pred):
        s, e = SOLVER[eq](f), EXACT[eq](f)
        rows.append({"net_vs_solver": rel(p, s), "net_vs_exact": rel(p, e), "solver_vs_exact": rel(s, e),
                     "change": rel(f, s)})
    return rows


def summarise(rows):
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out = {f"{k}_mean": float(v.mean()) for k, v in a.items()}
    out.update({f"{k}_max": float(v.max()) for k, v in a.items()})
    out["skill"] = 1.0 - out["net_vs_solver_mean"] / max(1e-12, out["change_mean"])
    return out


def score_all(eq, predict, sets, preset_names=None):
    res = {}
    for name, fields in sets.items():
        rows = score(eq, predict, fields)
        res[name] = summarise(rows)
        if name == "page presets" and preset_names:
            res[name]["per_field"] = {pn: r for pn, r in zip(preset_names, rows)}
    rows = score(eq, predict, standing_modes(eq))
    res["single standing modes (Lab check 1)"] = summarise(rows)
    return res
