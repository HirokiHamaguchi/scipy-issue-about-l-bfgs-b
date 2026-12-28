"""Run with spin python in each SciPy build, then compare the two JSON files."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


def solve(fun, x0, *, bounds=None, trace=False, **options):
    from scipy.optimize import _lbfgsb, minimize

    history = hashlib.sha256()
    states = []
    setulb = _lbfgsb.setulb

    def observe(*args):
        setulb(*args)
        x, task, isave, dsave = args[1], args[11], args[13], args[14]
        if task[0] == 3:  # FG
            history.update(x.tobytes())
            if bounds is not None:
                assert np.all(x >= bounds.lb) and np.all(x <= bounds.ub)
            if trace:
                states.append(dict(x=x.tolist(), skipped=int(isave[25]),
                                   head=int(isave[26]), col=int(isave[27]),
                                   updates=int(isave[30]), iword=int(isave[36]),
                                   theta=float(dsave[0])))

    opts = dict(maxiter=4000, gtol=1e-8, ftol=0.0, maxcor=10)
    opts.update(options)
    with patch.object(_lbfgsb, "setulb", observe):
        r = minimize(fun, x0, method="L-BFGS-B", jac=True, bounds=bounds, options=opts)
    assert np.isfinite(r.fun) and np.isfinite(r.x).all() and np.isfinite(r.jac).all()
    return dict(status=int(r.status), message=r.message, nit=r.nit, nfev=r.nfev,
                njev=r.njev, f=float(r.fun), grad_inf=float(np.max(abs(r.jac))),
                x=r.x.tolist(), history=history.hexdigest(), states=states)


def piecewise(x, linear=False):
    t = x[0] - 1
    if t > 0:
        return 0.625 + 1.25*t + 0.125*t*t, np.array([1.25 + 0.25*t])
    if linear:
        return 0.625 + 1.25*t, np.array([1.25])
    return 0.625*x[0]**2, 1.25*x


def diagonal(n, condition, scale=1.0):
    weights = scale * np.geomspace(1, condition, n)

    def objective(x):
        g = weights*x
        return 0.5*(x @ g), g

    return objective


def run():
    import scipy
    from scipy.optimize import Bounds, rosen, rosen_der

    print(scipy.__version__, scipy.__file__)
    cases = {}
    reset = cases["reset"] = solve(piecewise, [2.0], maxls=1, trace=True)
    states = reset["states"]
    np.testing.assert_allclose([s["x"][0] for s in states], [2, 1, -4, -0.25, 0],
                               atol=1e-13)
    assert reset["status"] == 0 and states[2]["col"] == 1
    assert states[3]["col"] == states[3]["updates"] == states[3]["head"] == 0
    assert states[3]["theta"] == 1.0

    # A linear tail reaches the line search step limit with unchanged gradient.
    # Stop after three iterations, since this diagnostic has no minimum.
    skip = cases["skip"] = solve(lambda x: piecewise(x, linear=True), [2.0],
                                 maxiter=3, maxls=50, trace=True)
    after = next(s for s in skip["states"] if s["skipped"] == 1)
    assert after["col"] == after["updates"] == 1 and after["iword"] == 0
    np.testing.assert_allclose(after["theta"], 0.25)
    print("Reset and skipped update verified")

    x0 = np.ones(10)
    fun = diagonal(10, 100)
    cases["first"] = solve(fun, x0, maxiter=1)
    for name, bounds in [
        ("wide", Bounds(-10, 10)), ("active", Bounds(0.2, 2)),
        ("fixed", Bounds([1] + [-2]*9, [1] + [2]*9)),
        ("infinite", Bounds(-np.inf, np.inf)),
    ]:
        cases[name] = solve(fun, x0, bounds=bounds)
        assert cases[name]["status"] == 0
        np.testing.assert_allclose(cases[name]["x"], np.clip(np.zeros(10), bounds.lb,
                                                            bounds.ub), atol=1e-6)

    for m in (1, 3, 10):
        for n in (1, 10, 100):
            for condition in (100, 10000, 100000000):
                key = f"diag/{n}/{condition}/{m}"
                wrap = n == 10 and condition == 100
                r = cases[key] = solve(diagonal(n, condition), np.ones(n),
                                       maxcor=m, trace=wrap)
                if wrap:
                    assert any(s["updates"] > m and s["col"] == m and
                               s["head"] == (s["updates"] - m) % m for s in r["states"])
                if condition == 100:
                    assert r["status"] == 0 and r["grad_inf"] <= 1e-8
        for scale in (1e-8, 1.0, 1e8):
            # Keep the tolerance on the unscaled gradient constant.
            r = cases[f"scale/{scale}/{m}"] = solve(
                diagonal(10, 100, scale), x0, maxcor=m, gtol=scale*1e-8)
            assert r["status"] == 0 and r["grad_inf"] <= scale*1e-8
        r = cases[f"rosen/{m}"] = solve(lambda x: (rosen(x), rosen_der(x)),
                                        [-1.2, 1.0], maxcor=m)
        assert r["status"] == 0
        np.testing.assert_allclose(r["x"], 1, atol=1e-6, rtol=0)
    assert cases["infinite"]["history"] == cases["diag/10/100/10"]["history"]
    print(len(cases), "cases checked")
    return cases


def compare(paths):
    a, b = [json.loads(path.read_text()) for path in paths]
    assert a.keys() == b.keys()
    for key in ("first", "wide", "active", "fixed"):
        assert a[key] == b[key], key
    print("First iteration and bounded runs match exactly")
    print("case: status, iterations, evaluations, objective, gradient infinity norm")
    for key in a:
        print(key, *(tuple(r[key][k] for k in ("status", "nit", "nfev", "f", "grad_inf"))
                     for r in (a, b)))
    print("Changed termination messages:", [k for k in a if a[k]["message"] != b[k]["message"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--compare", type=Path, nargs=2)
    args = parser.parse_args()
    if args.output:
        args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
    else:
        compare(args.compare)
