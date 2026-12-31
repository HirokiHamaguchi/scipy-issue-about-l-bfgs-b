"""Shared paths, build checks and sequential worker processes."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tmp"
DATA = ROOT / "benchmark"
RESULTS = ROOT / "results"
CACHE = TMP / "pycutest-cache"
VARIANTS = ("baseline", "patched")
SETTINGS = {"default": {}, "ftol0": {"ftol": 0.0}, "maxcor1": {"maxcor": 1}}
DIMENSIONS = (500, 1000, 3000, 5000, 7500, 9000, 10000, 11000, 12000, 13000,
              14000, 15000, 20000, 30000, 50000, 75000, 100000, 300000, 1000000)
ITERATIONS = {"zero_chain": 300, "diagonal": 100}
REPEATS = 5
TIMEOUT = 3600


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def emit(result):
    print("RESULT " + json.dumps(result, allow_nan=False), flush=True)


def command(variant, module, *args):
    site, = (TMP / variant / "build-install/usr/lib").glob("python*/site-packages")
    env = dict(os.environ, PYTHONPATH=str(site), PYCUTEST_CACHE=str(CACHE))
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                "GOTO_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS"):
        env.pop(key, None)
    return {"args": [sys.executable, "-m", "src." + module, *args], "cwd": ROOT, "env": env,
                "stdout": subprocess.PIPE, "text": True}


def invoke(variant, module, *args):
    proc = subprocess.run(**command(variant, module, *args), check=True, timeout=TIMEOUT)
    line, = [s for s in proc.stdout.splitlines() if s.startswith("RESULT ")]
    return json.loads(line[7:])


def metadata():
    patch = ROOT / "unconstrained_two_loop.patch"
    source = "scipy/optimize/src/lbfgsb.c"
    original = TMP / "baseline" / source
    expected = subprocess.check_output(["patch", "-s", "--batch", "--fuzz=0", "-o", "-", original],
                                       input=patch.read_bytes())
    if expected != (TMP / "patched" / source).read_bytes():
        raise ValueError("The patched source differs from the patch")
    builds = {}
    for v in VARIANTS:
        info = invoke(v, "common", v)
        head = subprocess.check_output(["git", "-C", TMP / v, "rev-parse", "HEAD"], text=True)
        if info["revision"] != head.strip():
            raise ValueError(f"Rebuild {v} at its current revision")
        builds[v] = info
    a, b = builds.values()
    if a["binary"] == b["binary"] or (a | {"binary": None}) != (b | {"binary": None}):
        raise ValueError("Expected matching configurations and distinct L-BFGS-B binaries")
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return {"cpu": cpu, "os": platform.release(), "python": platform.python_version(),
                "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(), "builds": builds,
                "cutest": {k: os.environ[k] for k in ("CUTEst_version", "SIFDecode_version", "sif_version")},
                "settings": SETTINGS, "timeout_seconds": TIMEOUT,
                "quadratics": {"dimensions": list(DIMENSIONS), "iterations": ITERATIONS, "repeats": REPEATS,
                                "maxcor": 10, "ftol": 0, "gtol": 0}}


def check_environment():
    if json.loads((DATA / "metadata.json").read_text()) != metadata():
        raise ValueError("Environment changed. Check benchmark/metadata.json before continuing.")


if __name__ == "__main__":
    from importlib.metadata import version

    import numpy as np
    import scipy
    from scipy.optimize import _lbfgsb
    from threadpoolctl import threadpool_info

    binary = Path(_lbfgsb.__file__)
    if not binary.is_relative_to(TMP / sys.argv[1] / "build-install"):
        raise RuntimeError("Unexpected SciPy import")
    if binary.stat().st_mtime_ns < (TMP / sys.argv[1] / "scipy/optimize/src/lbfgsb.c").stat().st_mtime_ns:
        raise RuntimeError(f"Rebuild {sys.argv[1]} after editing lbfgsb.c")
    config = scipy.show_config(mode="dicts")
    pools = [{k: pool[k] for k in ("internal_api", "version", "num_threads", "architecture")}
             for pool in threadpool_info() if pool["user_api"] == "blas"]
    emit({"revision": scipy.version.git_revision, "numpy": np.__version__, "pycutest": version("pycutest"),
              "binary": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "blas": sorted(pools, key=str), "compilers": {k: config["Compilers"][k]["version"]
              for k in ("c", "c++", "cython")}, "lapack": config["Build Dependencies"]["lapack"]["name"]})
