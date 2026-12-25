"""Run every test with coverage on a clean Linux container, the way continuous integration will.

    set PYTHONIOENCODING=utf-8
    python -m modal run NeuraFlow_Studio/scripts/ci_modal.py

The container has torch (CPU build), so the model tests that skip on a laptop without torch run here too,
and the byte parity test of the case builder runs on Linux, where the golden hashes were made. The car
preprocessing tests (7_Code/cars3d/test_prep_core.py) run in the same container. Lint runs last. Since 19 December
2026 the result files are in the image too, so the promotion gates and the car results are rechecked here as on
GitHub.

The summary, every test with its outcome and time, and the coverage per file are written to
docs/results/evals/test_suite_<date>.json; the JUnit files go next to it.
"""
import datetime
import json
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
STUDIO = os.path.dirname(HERE)
ROOT = os.path.dirname(STUDIO)
CARS = os.path.join(ROOT, "7_Code", "cars3d")
IGNORE = ["**/__pycache__/**", "**/*.pyc"]

image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libgl1", "libxrender1", "libglib2.0-0")
         .pip_install("numpy<2.3", "scipy", "optuna==4.1.0", "fastapi>=0.110", "pydantic>=2.6", "sqlalchemy>=2.0",
                      "uvicorn>=0.29", "httpx>=0.27", "pytest>=8", "pytest-cov", "scikit-learn",
                      "pyvista==0.44.2", "vtk==9.3.1", "airfrans==0.1.5.1", "ruff", "pandas<2.3")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
         .add_local_dir(os.path.join(STUDIO, "src"), "/repo/src", ignore=IGNORE)
         .add_local_dir(os.path.join(STUDIO, "services"), "/repo/services", ignore=IGNORE)
         .add_local_dir(os.path.join(STUDIO, "tests"), "/repo/tests", ignore=IGNORE)
         .add_local_dir(os.path.join(STUDIO, "scripts"), "/repo/scripts", ignore=IGNORE)
         .add_local_dir(os.path.join(STUDIO, "examples"), "/repo/examples", ignore=IGNORE)
         .add_local_file(os.path.join(STUDIO, "pyproject.toml"), "/repo/pyproject.toml")
         # the result files and the Studio bundle: the promotion registry and the car results are checked against
         # them (19 December 2026); total_drag.py sits where the tests look for it, beside the Studio folder
         .add_local_dir(os.path.join(STUDIO, "docs", "results"), "/repo/docs/results", ignore=IGNORE + ["**/*.md"])
         .add_local_file(os.path.join(STUDIO, "web", "studio", "data", "data.js"), "/repo/web/studio/data/data.js")
         .add_local_file(os.path.join(CARS, "total_drag.py"), "/7_Code/cars3d/total_drag.py")
         .add_local_file(os.path.join(CARS, "prep_core.py"), "/repo/cars3d/prep_core.py")
         .add_local_file(os.path.join(CARS, "test_prep_core.py"), "/repo/cars3d/test_prep_core.py"))
app = modal.App("neuraflow-ci", image=image)


def _junit(path, suite):
    import xml.etree.ElementTree as ET
    out = []
    for tc in ET.parse(path).getroot().iter("testcase"):
        outcome = "passed"
        msg = ""
        for tag in ("failure", "error", "skipped"):
            el = tc.find(tag)
            if el is not None:
                outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                msg = (el.get("message") or "")[:200]
        out.append({"suite": suite, "file": tc.get("classname", ""), "name": tc.get("name", ""),
                    "time_s": round(float(tc.get("time", 0) or 0), 3), "outcome": outcome, "message": msg})
    return out


def _coverage(path, strip):
    d = json.load(open(path))
    files = {k.replace(strip, ""): {"statements": v["summary"]["num_statements"],
                                     "covered": v["summary"]["covered_lines"],
                                     "percent": round(v["summary"]["percent_covered"], 1)}
             for k, v in d["files"].items()}
    t = d["totals"]
    return {"statements": t["num_statements"], "covered": t["covered_lines"],
            "percent": round(t["percent_covered"], 1), "files": files}


@app.function(cpu=8, memory=8192, timeout=1800)
def run_tests() -> dict:
    import subprocess
    import sys
    import time

    env = dict(os.environ, PYTHONPATH="/repo/src:/repo", PYTHONHASHSEED="0")
    res = {"python": sys.version.split()[0]}
    import numpy
    import torch
    # plain strings: torch's version object would need torch on the laptop to unpickle
    res["versions"] = {"numpy": str(numpy.__version__), "torch": str(torch.__version__)}
    import scipy
    res["versions"]["scipy"] = str(scipy.__version__)

    # The byte parity test of the case builder depends on the last bit of sin, cos and exp, and NumPy computes
    # those with different vector code on different processors. On 12 November 2026 the four parity tests failed
    # in this container with unchanged code and libraries, so the machine is recorded with every run, and the
    # parity tests are repeated with the AVX512 code paths switched off to see which path the golden files match.
    cpu = {"model": "", "flags": []}
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("model name") and not cpu["model"]:
                cpu["model"] = ln.split(":", 1)[1].strip()
            if ln.startswith("flags") and not cpu["flags"]:
                cpu["flags"] = ln.split(":", 1)[1].split()
    except OSError:
        pass
    res["cpu"] = {"model": cpu["model"], "avx2": "avx2" in cpu["flags"], "avx512f": "avx512f" in cpu["flags"]}
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as feats
        res["cpu"]["numpy_features"] = sorted(k for k, v in feats.items() if v)
    except Exception as e:  # the private module moved between NumPy versions
        res["cpu"]["numpy_features"] = [f"unavailable: {type(e).__name__}"]
    parity = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_case_builder.py", "-k",
              "byte_identical"]
    off = " ".join(f for f in ("AVX512F", "AVX512CD", "AVX512_SKX", "AVX512_CLX", "AVX512_CNL", "AVX512_ICL",
                               "AVX512_SPR") if f in res["cpu"]["numpy_features"])
    res["parity"] = {}
    for label, extra in (("default", {}), ("avx512_off", {"NPY_DISABLE_CPU_FEATURES": off} if off else None)):
        if extra is None:
            res["parity"][label] = {"skipped": "this processor has no AVX512"}
            continue
        r = subprocess.run(parity, cwd="/repo", env=dict(env, **extra), capture_output=True, text=True)
        res["parity"][label] = {"returncode": r.returncode, "tail": (r.stdout[-200:] + r.stderr[-200:]).strip()}
    # case by case: does blockMeshDict match its golden hash on this machine, and if not, by how much do its
    # numbers differ from the golden text? Where it matches, the text is sent back so that the golden copy can
    # be written once (tests/golden/blockMeshDict).
    import hashlib
    import tempfile
    from pathlib import Path
    sys.path[:0] = ["/repo/src", "/repo"]
    from neuraflow.cfd.case import AirfoilCase, build_case
    from tests.test_case_builder import numeric_difference
    golden = json.load(open("/repo/tests/golden/case_hashes.json"))
    res["parity"]["cases"], res["golden_blockmesh"] = {}, {}
    for name in golden:
        root = Path(tempfile.mkdtemp()) / "case"
        build_case(AirfoilCase.from_name(name), root)
        raw = (root / "system" / "blockMeshDict").read_bytes()
        same = hashlib.sha256(raw).hexdigest() == golden[name]["files"]["system/blockMeshDict"]
        rec = {"blockMeshDict_hash_matches": same}
        ref = Path(f"/repo/tests/golden/blockMeshDict/{name}.txt")
        if same:
            res["golden_blockmesh"][name] = raw.decode("utf-8")
        elif ref.exists():
            rec["largest_relative_difference"] = numeric_difference(raw.decode("utf-8"), ref.read_text())
        res["parity"]["cases"][name] = rec

    t0 = time.time()
    a = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs",
                        "--cov=src/neuraflow", "--cov=services/api", "--cov-report=json:/tmp/cov_studio.json",
                        "--cov-report=term", "--junitxml=/tmp/junit_studio.xml", "tests"],
                       cwd="/repo", env=env, capture_output=True, text=True)
    res["studio_seconds"] = round(time.time() - t0, 1)
    res["studio_tail"] = (a.stdout[-5000:] + a.stderr[-2000:])
    res["studio_returncode"] = a.returncode

    t0 = time.time()
    b = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs",
                        "--cov=prep_core", "--cov-report=json:/tmp/cov_cars.json",
                        "--junitxml=/tmp/junit_cars.xml", "test_prep_core.py"],
                       cwd="/repo/cars3d", env=dict(env, PYTHONPATH="/repo/cars3d"), capture_output=True, text=True)
    res["cars_seconds"] = round(time.time() - t0, 1)
    res["cars_tail"] = (b.stdout[-3000:] + b.stderr[-1500:])
    res["cars_returncode"] = b.returncode

    c = subprocess.run([sys.executable, "-m", "ruff", "check", "src", "services", "scripts", "tests"],
                       cwd="/repo", capture_output=True, text=True)
    res["ruff_returncode"] = c.returncode
    res["ruff_tail"] = (c.stdout[-2000:] + c.stderr[-500:])

    tests = []
    for path, suite in (("/tmp/junit_studio.xml", "studio"), ("/tmp/junit_cars.xml", "cars3d")):
        if os.path.exists(path):
            tests += _junit(path, suite)
    res["tests"] = tests
    counts = {}
    for t in tests:
        counts[t["outcome"]] = counts.get(t["outcome"], 0) + 1
    res["counts"] = counts
    res["coverage"] = {}
    if os.path.exists("/tmp/cov_studio.json"):
        res["coverage"]["studio"] = _coverage("/tmp/cov_studio.json", "/repo/")
    if os.path.exists("/tmp/cov_cars.json"):
        res["coverage"]["cars3d"] = _coverage("/tmp/cov_cars.json", "/repo/cars3d/")
    res["junit"] = {}
    for path in ("/tmp/junit_studio.xml", "/tmp/junit_cars.xml"):
        if os.path.exists(path):
            res["junit"][os.path.basename(path)] = open(path).read()
    return res


def _wait(call, tries=120):
    """Wait for the spawned run, polling every 30 s.

    On 11 December 2026 the laptop lost its connection while waiting on run_tests.remote() ("Deadline exceeded")
    and the app stopped with the tests unfinished. A spawned call keeps running in the cloud, so a lost
    connection or a poll timeout only means we ask again."""
    import time
    for _ in range(tries):
        try:
            return call.get(timeout=30)
        except Exception as e:  # modal raises its own TimeoutError and ConnectionError types
            if "Timeout" not in type(e).__name__ and "Connection" not in type(e).__name__:
                raise
            time.sleep(5)
    raise RuntimeError("the test run did not finish within an hour")


@app.local_entrypoint()
def main():
    res = _wait(run_tests.spawn())
    day = datetime.date.today().isoformat()
    out_dir = os.path.join(STUDIO, "docs", "results", "evals")
    os.makedirs(out_dir, exist_ok=True)
    for name, text in res.pop("junit").items():
        with open(os.path.join(out_dir, name.replace(".xml", f"_{day}.xml")), "w", encoding="utf-8") as f:
            f.write(text)
    gdir = os.path.join(STUDIO, "tests", "golden", "blockMeshDict")
    os.makedirs(gdir, exist_ok=True)
    for name, text in res.pop("golden_blockmesh", {}).items():
        path = os.path.join(gdir, f"{name}.txt")
        if not os.path.exists(path):              # written once, byte for byte, never replaced
            with open(path, "wb") as f:
                f.write(text.encode("utf-8"))
            print("golden blockMeshDict written:", os.path.basename(path))
    print("parity", json.dumps(res.get("parity", {}).get("cases", {})), "| processor", res.get("cpu", {}))
    res["date"] = day
    with open(os.path.join(out_dir, f"test_suite_{day}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("counts", res["counts"], "studio", res["studio_seconds"], "s, cars", res["cars_seconds"], "s")
    for k, v in res["coverage"].items():
        print("coverage", k, v["percent"], "percent of", v["statements"], "statements")
    print("ruff return code", res["ruff_returncode"])
    print(res["studio_tail"][-1500:])
