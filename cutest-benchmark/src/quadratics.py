"""Alternate the two full builds for each fixed-iteration workload."""
import json
import sys
import time

from .common import DATA, DIMENSIONS, ITERATIONS, REPEATS, VARIANTS, emit, invoke, save


def measure(family, n):
    import numpy as np
    from scipy.optimize import minimize

    if family == "zero_chain":
        x0 = np.zeros(n)

        def fun(x):
            d = x[:-1] - x[1:]
            return float(0.5*x[0]**2 - x[0] + 0.5*np.sum(d*d))

        def jac(x):
            d = x[:-1] - x[1:]
            g = np.zeros_like(x)
            g[0] = x[0] - 1
            g[:-1] += d
            g[1:] -= d
            return g
    else:
        x0 = np.ones(n)
        weights = np.arange(1, n + 1, dtype=float)

        def fun(x):
            return float(0.5 * np.sum(weights*x*x))

        def jac(x):
            return weights*x

    def solve(limit):
        return minimize(fun, x0.copy(), jac=jac, method="L-BFGS-B",
                        options={"maxcor": 10, "maxiter": limit, "maxfun": 50*limit+100,
                                     "ftol": 0.0, "gtol": 0.0})

    solve(5)
    start = time.perf_counter()
    r = solve(ITERATIONS[family])
    elapsed = time.perf_counter() - start
    if r.nit != ITERATIONS[family] or r.status != 1:
        raise RuntimeError(f"{family} {n}: {r.message}")
    return {"seconds": elapsed, "nit": r.nit, "nfev": r.nfev, "fun": float(r.fun),
                "grad_inf": float(np.max(abs(r.jac)))}


def main():
    path = DATA / "quadratics.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    done = {(r["family"], r["n"], r["repeat"], r["variant"]) for r in rows}
    for family in ITERATIONS:
        for n in DIMENSIONS:
            for i in range(REPEATS):
                for v in (VARIANTS if i % 2 == 0 else VARIANTS[::-1]):
                    if (family, n, i, v) in done:
                        continue
                    print(family, n, i+1, v, flush=True)
                    result = invoke(v, "quadratics", family, str(n))
                    rows.append(dict(family=family, n=n, repeat=i, variant=v, **result))
                    save(path, rows)


if __name__ == "__main__":
    emit(measure(sys.argv[1], int(sys.argv[2])))
