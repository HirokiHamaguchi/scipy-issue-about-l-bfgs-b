"""Run CUTEst problems from results/problems.csv with both local SciPy builds.

    python benchmark.py ROSENBR BIGGS3
    python benchmark.py                         # resume all
    python benchmark.py ROSENBR --overwrite --repeats 3
"""

import argparse
import asyncio
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import time

from prepare import CACHE, ROOT, TMP

OUTPUT = ROOT / "benchmark"
SETTINGS = {"default": {}, "ftol0": {"ftol": 0.0}, "maxcor1": {"maxcor": 1}}
VARIANTS = ("baseline", "patched")
TIMEOUT = 1800
EXIT_TIMEOUT = 30


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    os.replace(tmp, path)


def solve(p, bounds, options):
    import numpy as np
    from scipy.optimize import minimize

    def objective(x):
        return p.obj(x, gradient=True)

    x0 = p.x0.copy()
    start = time.perf_counter()
    r = minimize(objective, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                 options=options)
    elapsed = time.perf_counter() - start
    g = r.jac
    # Same componentwise projection as L-BFGS-B, avoiding cancellation in x-(x-g).
    pg = g if bounds is None else np.clip(g, r.x - bounds.ub, r.x - bounds.lb)
    result = dict(success=bool(r.success), status=int(r.status), message=str(r.message),
                  nit=int(r.nit), nfev=int(r.nfev), njev=int(r.njev), elapsed=elapsed,
                  x_hash=digest(r.x.tobytes()), grad_hash=digest(g.tobytes()))
    for key, value in (("fun", r.fun), ("grad_inf", np.max(abs(g))),
                       ("projected_grad_inf", np.max(abs(pg)))):
        result[key] = float(value) if np.isfinite(value) else None
    if not np.isfinite(r.x).all() or None in result.values():
        result["error"] = "nonfinite"
    return result


def worker(name, variant, revision, n, kind, *settings):
    import numpy as np
    import pycutest
    import scipy
    from scipy.optimize import Bounds, _lbfgsb
    from threadpoolctl import threadpool_info

    if scipy.version.git_revision != revision or not all(
        Path(mod.__file__).is_relative_to(TMP / variant / "build-install")
        for mod in (scipy, _lbfgsb)
    ):
        raise RuntimeError("Wrong SciPy build")
    pools = threadpool_info()
    if not pools or any(pool["num_threads"] != 1 for pool in pools):
        raise RuntimeError(f"Unexpected thread pools: {pools}")
    if not (CACHE / "pycutest_cache_holder" / name / "__init__.py").is_file():
        raise RuntimeError(f"Missing cache for {name}")
    p = pycutest.import_problem(name, drop_fixed_variables=True)
    lb = np.where(p.bl <= -1e20, -np.inf, p.bl)
    ub = np.where(p.bu >= 1e20, np.inf, p.bu)
    bounded = np.isfinite(lb).any() or np.isfinite(ub).any()
    if p.m or p.n != int(n) or bounded != (kind == "B") or np.any(p.vartype):
        raise RuntimeError(f"{name} differs from problems.csv")
    bounds = Bounds(lb, ub) if bounded else None
    print("READY", flush=True)
    for setting in settings:
        try:
            result = solve(p, bounds, SETTINGS[setting])
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            result = {"error": str(exc), "exception": type(exc).__name__}
        print("RESULT " + json.dumps(result, allow_nan=False), flush=True)


async def finish(proc, label, *, abort=False):
    # Drain stdout while waiting. An unread full pipe can block child exit.
    if not abort:
        try:
            output, _ = await asyncio.wait_for(proc.communicate(), EXIT_TIMEOUT)
        except TimeoutError:
            print(label, "exit timeout after saving results", flush=True)
        else:
            if output:
                print(label, output.decode(errors="replace").strip(), flush=True)
            if proc.returncode:
                raise RuntimeError(f"{label} exited with {proc.returncode}")
            return
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(proc.communicate(), EXIT_TIMEOUT)
    except TimeoutError as exc:
        raise RuntimeError(f"{label} did not shut down") from exc
    if not abort and proc.returncode not in (0, -signal.SIGKILL):
        raise RuntimeError(f"{label} exited with {proc.returncode}")


async def run_variant(data, path, variant, site):
    records = data[variant]
    pending = [key for key in SETTINGS for _ in range(data["repeats"] - len(records[key]))]
    if not pending:
        return
    name = data["name"]
    label = f"{name} {variant}"
    print(label, "loading", flush=True)
    env = dict(os.environ, PYTHONPATH=str(site), PYCUTEST_CACHE=str(CACHE),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1")
    proc = await asyncio.create_subprocess_exec(
        sys.executable, __file__, "--worker", name, variant, data["revision"],
        str(data["n"]), data["kind"], *pending, env=env, stdout=asyncio.subprocess.PIPE)

    async def receive(prefix):
        while line := await proc.stdout.readline():
            if line.startswith(prefix):
                return line[len(prefix):]
            print(name, line.decode(errors="replace").strip())
        try:
            code = await asyncio.wait_for(proc.wait(), EXIT_TIMEOUT)
        except TimeoutError as exc:
            raise RuntimeError(f"{label} closed stdout before finishing") from exc
        if code in (-signal.SIGSEGV, -signal.SIGABRT, -signal.SIGFPE) and stage != "import":
            records[stage].append({"error": signal.Signals(-code).name})
            save(path, data)
        raise RuntimeError(f"{name} {variant} exited early ({code})")

    stage = "import"
    try:
        await asyncio.wait_for(receive(b"READY"), TIMEOUT)
        while pending:
            stage = pending[0]
            result = json.loads(await asyncio.wait_for(receive(b"RESULT "), TIMEOUT))
            records[stage].append(result)
            pending.pop(0)
            save(path, data)
            print(label, stage, result.get("error", result.get("message")), flush=True)
            if data["kind"] == "B" and variant == "patched":
                ref = data["baseline"][stage][len(records[stage]) - 1]
                if "error" not in ref and "error" not in result:
                    if (ref | {"elapsed": 0}) != (result | {"elapsed": 0}):
                        raise RuntimeError(f"Bounded results differ: {name} {stage}")
        await finish(proc, label)
    except TimeoutError:
        print(name, variant, stage, "timeout", flush=True)
        if stage == "import":
            for key in pending:
                records[key].append({"error": "import timeout"})
            pending.clear()
        else:
            records[pending.pop(0)].append({"error": "solve timeout"})
        save(path, data)
    finally:
        if proc.returncode is None:
            await finish(proc, label, abort=True)
    if pending:  # start a fresh process after a timed-out solve
        await run_variant(data, path, variant, site)


def load(row, meta, args):
    name = row["name"]
    path = OUTPUT / f"{name}.json"
    expected = dict(meta, name=name, n=int(row["n"]), kind=row["effective_problem_type"])
    if path.exists() and not args.overwrite:
        data = json.loads(path.read_text())
        if args.repeats is not None:
            expected["repeats"] = args.repeats
        if any(data.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{path} has different settings. Use --overwrite to replace it.")
        if any(len(data[v][s]) > data["repeats"] for v in VARIANTS for s in SETTINGS):
            raise ValueError(f"Invalid counts in {path}")
    else:
        data = dict(expected, repeats=args.repeats or 1)
        for v in VARIANTS:
            data[v] = {key: [] for key in SETTINGS}
    return path, data


async def main(args):
    with (ROOT / "results/problems.csv").open() as src:
        rows = {r["name"]: r for r in csv.DictReader(src) if r["status"] == "ok"}
    names = sorted(set(args.names or rows), key=lambda k: (-float(rows[k]["import_seconds"]), k))
    sites = {}
    revisions = set()
    for v in VARIANTS:
        sites[v], = (TMP / v / "build-install/usr/lib").glob("python*/site-packages")
        revisions.add(runpy.run_path(str(sites[v] / "scipy/version.py"))["git_revision"])
    revision, = revisions
    meta = dict(revision=revision, patch_sha256=digest((ROOT / "unconstrained_two_loop.patch").read_bytes()),
                settings=SETTINGS, blas_threads=1)
    jobs = [load(rows[name], meta, args) for name in names]
    limit = asyncio.Semaphore(args.jobs)

    async def run(path, data):
        async with limit:
            for variant in VARIANTS:
                await run_variant(data, path, variant, sites[variant])
            print(data["name"], "done", flush=True)

    async with asyncio.TaskGroup() as group:
        for path, data in jobs:
            if not all(len(data[v][s]) == data["repeats"] for v in VARIANTS for s in SETTINGS):
                group.create_task(run(path, data))
            else:
                print(data["name"], "skipped")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("names", nargs="*", help="problem names (default: all)")
        parser.add_argument("--jobs", type=int, default=8, choices=range(1, 9))
        parser.add_argument("--overwrite", action="store_true", help="replace selected results")
        parser.add_argument("--repeats", type=int, help="runs per setting (default: saved count or 1)")
        args = parser.parse_args()
        if args.repeats is not None and args.repeats < 1:
            parser.error("--repeats must be positive")
        OUTPUT.mkdir(exist_ok=True)
        with open(__file__) as script:
            fcntl.flock(script, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(main(args))
