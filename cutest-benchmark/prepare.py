"""Check default U/X/B problems with both local SciPy builds, without solving."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor


ROOT = Path(__file__).resolve().parent
TMP = ROOT / "tmp"
CACHE = TMP / "pycutest-cache"
LOG = TMP / "logs/prepare"
FIELDS = ("name classification n_full n_fixed n m finite_lower_bounds "
          "finite_upper_bounds effective_problem_type initial_bound_violation "
          "initial_objective initial_grad_inf start_objective start_grad_inf "
          "cached import_seconds status error").split()


def evaluate(p, row):
    import numpy as np

    row.update(n_full=p.n_full, n_fixed=p.n_fixed, n=p.n, m=p.m)
    if p.m or not p.n or np.any(p.vartype != 0):
        row.update(status="unsupported", error="Check constraints, n or variable types")
        return
    lb = np.where(p.bl <= -1e20, -np.inf, p.bl)
    ub = np.where(p.bu >= 1e20, np.inf, p.bu)
    if not (np.all(lb <= ub) and np.all(np.isfinite(p.x0))):
        raise ValueError("Invalid bounds or initial point")
    nl, nu = int(np.isfinite(lb).sum()), int(np.isfinite(ub).sum())
    x = np.clip(p.x0, lb, ub)
    row.update(finite_lower_bounds=nl, finite_upper_bounds=nu,
               effective_problem_type="B" if nl or nu else "U",
               initial_bound_violation=float(np.max(abs(x - p.x0))))
    digest = hashlib.sha256()
    for a in (p.x0, lb, ub):
        digest.update(a.tobytes())
    for label, point in (("initial", p.x0), ("start", x)):
        if label == "initial" or row["initial_bound_violation"]:
            f, g = p.obj(point, gradient=True)
        if g.shape != (p.n,):
            raise ValueError(f"Unexpected gradient shape {g.shape}")
        if not (np.isfinite(f) and np.isfinite(g).all()):
            row.update(status="nonfinite", error=f"Nonfinite {label} evaluation")
            continue
        row[label + "_objective"] = float(f)
        row[label + "_grad_inf"] = float(np.max(abs(g)))
        digest.update(g.tobytes())
    row["digest"] = digest.hexdigest()


def worker(name, variant):
    import scipy
    import pycutest
    from scipy.optimize import _lbfgsb
    from threadpoolctl import threadpool_info

    if not all(Path(mod.__file__).is_relative_to(TMP / variant / "build-install")
               for mod in (scipy, _lbfgsb)):
        raise RuntimeError("Unexpected SciPy path")
    pools = threadpool_info()
    if not pools or any(pool["num_threads"] != 1 for pool in pools):
        raise RuntimeError(str(pools))
    print(_lbfgsb.__file__, pools, flush=True)
    cached = (CACHE / "pycutest_cache_holder" / name).is_dir()
    if variant == "patched" and not cached:
        raise RuntimeError("Missing cache after baseline import")
    row = dict(status="ok", error="")
    stage = "reload" if cached else "compile"
    start = time.monotonic()
    try:
        p = pycutest.import_problem(name, drop_fixed_variables=True)
        elapsed = time.monotonic() - start
        stage = "evaluate"
        evaluate(p, row)
    except (MemoryError, OSError):
        raise
    except (RuntimeError, ValueError, ImportError, FloatingPointError) as exc:
        traceback.print_exc()
        row.update(status=stage, error=str(exc))
    if variant == "baseline":
        row.update(cached=cached, import_seconds=round(time.monotonic() - start
                   if stage != "evaluate" else elapsed, 4))
    (LOG / f"{name}-{variant}.json").write_text(json.dumps(row, allow_nan=False))


def check(item):
    name, classification = item
    base = dict(name=name, classification=classification)
    for variant in ("baseline", "patched"):
        site, = (TMP / variant / "build-install/usr/lib").glob("python*/site-packages")
        env = dict(os.environ, PYTHONPATH=str(site), PYCUTEST_CACHE=str(CACHE),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1")
        prefix = LOG / f"{name}-{variant}"
        with prefix.with_suffix(".log").open("w") as out:
            proc = subprocess.Popen([sys.executable, __file__, "--worker", name, variant],
                                    env=env, stdout=out, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                code = proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return dict(base, status="timeout", error=variant)
        if code in (-signal.SIGSEGV, -signal.SIGABRT, -signal.SIGFPE):
            return dict(base, status="crash", error=f"{variant}: {code}")
        if code:
            raise RuntimeError(f"Check {prefix}.log (exit {code})")
        row = json.loads(prefix.with_suffix(".json").read_text())
        if variant == "baseline":
            base.update(cached=row.pop("cached"), import_seconds=row.pop("import_seconds"))
            reference = row
            if row["status"] in ("compile", "reload"):
                break
        elif row["status"] == "reload":
            break
        elif row != reference:
            raise RuntimeError(f"Initial evaluation mismatch: {name}")
    row.pop("digest", None)
    return base | row


def main(args):
    db = Path(os.environ["MASTSIF"]) / "CLASSF.DB"
    problems = {}
    for line in db.read_text().splitlines():
        name, *parts = line.split()
        if parts[0][1] in "UXB":
            problems[name] = "".join(parts)
    if args.names:
        problems = {name: problems[name] for name in args.names}
    LOG.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out, ThreadPoolExecutor(args.jobs) as pool:
        writer = csv.DictWriter(out, FIELDS)
        writer.writeheader()
        # Only the parent schedules jobs. Each import runs in a fresh process.
        for i, row in enumerate(pool.map(check, problems.items(), buffersize=args.jobs), 1):
            writer.writerow(row)
            out.flush()
            print(i, row["name"], row["status"], row["error"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "results/problems.csv")
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
    else:
        main(args)
