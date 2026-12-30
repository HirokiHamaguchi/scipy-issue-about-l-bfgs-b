"""Run the September and November unconstrained workloads on two full builds."""
import csv
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "profiling-and-benchmarking"
RESULTS = ROOT / "results"
SEED = 261127
BUILDS = ("baseline", "patched")


def worker(build):
    sys.path.insert(0, str(SOURCE))
    import benchmark_lbfgsb as old
    from scipy.optimize import _lbfgsb
    import numpy as np

    prefix = ROOT / "tmp" / build / "build-install"
    assert all(Path(mod.__file__).is_relative_to(prefix) for mod in (old.scipy, _lbfgsb))
    pools = [p for p in old.threadpool_info() if p["user_api"] == "blas"]
    assert pools and all(p["num_threads"] == 1 for p in pools)
    print(json.dumps(dict(revision=old.scipy.version.git_revision, numpy=np.__version__,
                          python=sys.version.split()[0], pools=pools,
                          binary=sha256(Path(_lbfgsb.__file__).read_bytes()).hexdigest(),
                          dimensions=old.DIMENSIONS)), flush=True)

    class NovemberDiagonal(old.DiagonalQuadratic):
        def __init__(self, n):
            super().__init__(n)
            self.target = np.zeros(n)
            self.solution = np.zeros(n)

        def fun(self, x):
            delta = x - self.solution
            return float(0.5 * np.sum(self.weights * delta * delta))

        def jac(self, x):
            return self.weights * (x - self.target)

    for line in sys.stdin:
        suite, family, n, warmup = json.loads(line)
        cls = old.ZeroChainQuadratic if family == "zero_chain" else old.DiagonalQuadratic
        if suite == "nov" and family == "diagonal":
            cls = NovemberDiagonal
        problem = cls(n)
        if warmup:
            problem.iterations = 5
        start = time.perf_counter()
        result = old.solve(problem)
        seconds = time.perf_counter() - start
        assert result.nit == problem.iterations and result.status == 1, result.message
        assert np.isfinite(result.fun) and np.isfinite(result.jac).all()
        print(json.dumps(dict(seconds=seconds, nit=result.nit, nfev=result.nfev,
                              fun=result.fun, grad_inf=float(np.max(abs(result.jac))))), flush=True)
        del result, problem


def measure(workers, dimensions):
    rng = random.Random(SEED)
    rows = []
    checks = {}
    raw = RESULTS / "quadratics.json"
    for suite, sizes, repeats in (("nov", [1000, 10000, 100000], 12),
                                  ("sep", dimensions, 5)):
        labels = (*BUILDS, "control") if suite == "nov" else BUILDS
        cases = [(f, n) for n in sizes for f in ("zero_chain", "diagonal")]
        orders = {}
        for case in cases:
            orders[case] = []
            while len(orders[case]) < repeats:
                block = list(itertools.permutations(labels))
                rng.shuffle(block)
                orders[case].extend(block)
        for i in range(-1, repeats):
            shuffled = cases.copy()
            if i >= 0:
                rng.shuffle(shuffled)
            for f, n in shuffled:
                order = BUILDS if i < 0 else orders[f, n][i]
                for label in order:
                    build = "baseline" if label == "control" else label
                    proc = workers[build]
                    print(json.dumps([suite, f, n, i < 0]), file=proc.stdin, flush=True)
                    r = json.loads(proc.stdout.readline())
                    if i < 0:
                        continue
                    key = suite, f, n, build
                    audit = (r["nit"], r["nfev"], r["fun"], r["grad_inf"])
                    assert checks.setdefault(key, audit) == audit, key
                    rows.append(dict(suite=suite, family=f, n=n, repeat=i, variant=label, **r))
                if n == 1000000 and i >= 0:
                    print(suite, i+1, f, n, "done", flush=True)
            if i >= 0:
                raw.write_text(json.dumps(dict(metadata=metadata, rows=rows), indent=2))
                print(suite, i+1, "/", repeats, flush=True)
    return rows


def summarize(rows):
    with (RESULTS / "quadratics.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["suite", "family", "n", "repeats", "baseline_s", "patched_s",
                         "ratio_of_medians", "median_paired_ratio", "control_paired_ratio",
                         "baseline_nfev", "patched_nfev"])
        median = statistics.median
        for suite, f, n in sorted({(r["suite"], r["family"], r["n"]) for r in rows}):
            group = [r for r in rows if (r["suite"], r["family"], r["n"]) == (suite, f, n)]
            a, b, c = [[r for r in group if r["variant"] == v] for v in (*BUILDS, "control")]
            def paired(other):
                return median(x["seconds"]/y["seconds"] for x, y in zip(a, other, strict=True))
            ta, tb = (median(r["seconds"] for r in runs) for runs in (a, b))
            writer.writerow([suite, f, n, len(a), ta, tb, ta/tb, paired(b),
                             paired(c) if c else "", a[0]["nfev"], b[0]["nfev"]])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(sys.argv[1])
    else:
        os.sched_setaffinity(0, {2})
        metadata = dict(cpu=2, seed=SEED, patch=sha256((ROOT / "unconstrained_two_loop.patch").read_bytes()).hexdigest())
        workers = {}
        try:
            for build in BUILDS:
                site, = (ROOT / "tmp" / build / "build-install/usr/lib").glob("python*/site-packages")
                env = dict(os.environ, PYTHONPATH=str(site), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                           MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
                p = subprocess.Popen([sys.executable, __file__, build], env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                workers[build] = p
                metadata[build] = json.loads(p.stdout.readline())
            assert metadata["baseline"]["revision"] == metadata["patched"]["revision"]
            assert metadata["baseline"]["binary"] != metadata["patched"]["binary"]
            summarize(measure(workers, metadata["baseline"]["dimensions"]))
        finally:
            for p in workers.values():
                p.stdin.close()
                p.wait()
