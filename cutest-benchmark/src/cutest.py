"""One CUTEst problem at a time, with a checkpoint after each solve."""
import hashlib
import json
import signal
import subprocess
import sys
import time

from .common import DATA, SETTINGS, TIMEOUT, VARIANTS, command, emit, save


def digest(data):
    return hashlib.sha256(data).hexdigest()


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
    result = {"success": bool(r.success), "status": int(r.status), "message": str(r.message),
                  "nit": int(r.nit), "nfev": int(r.nfev), "njev": int(r.njev), "elapsed": elapsed,
                  "x_hash": digest(r.x.tobytes()), "grad_hash": digest(g.tobytes())}
    for key, value in (("fun", r.fun), ("grad_inf", np.max(abs(g))),
                       ("projected_grad_inf", np.max(abs(pg)))):
        result[key] = float(value) if np.isfinite(value) else None
    if not np.isfinite(r.x).all() or None in result.values():
        result["error"] = "nonfinite"
    return result


def worker(name, kind, n, *settings):
    import numpy as np
    from scipy.optimize import Bounds

    from .prepare import problem

    signal.alarm(TIMEOUT)
    p, lb, ub = problem(name)
    bounded = np.isfinite(lb).any() or np.isfinite(ub).any()
    if p.n != int(n) or bounded != (kind == "B"):
        raise ValueError(f"Dimension or bounds changed for {name}")
    bounds = Bounds(lb, ub) if kind == "B" else None
    emit("ready")
    for setting in settings:
        signal.alarm(TIMEOUT)
        try:
            emit(solve(p, bounds, SETTINGS[setting]))
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            emit({"error": str(exc)})
    signal.alarm(30)  # also bound the interpreter shutdown after the last solve


def run(path, data, variant):
    name = path.stem
    records = data[variant]
    pending = [s for s in SETTINGS for _ in range(data["repeats"] - len(records[s]))]
    while pending:
        print(name, variant, "loading", flush=True)
        ready = False
        cmd = command(variant, "cutest", name, data["kind"], str(data["n"]), *pending)
        with subprocess.Popen(**cmd) as proc:
            try:
                for line in proc.stdout:
                    if not line.startswith("RESULT "):
                        print(line, end="")
                        continue
                    result = json.loads(line[7:])
                    if result == "ready":
                        ready = True
                        continue
                    setting = pending.pop(0)
                    records[setting].append(result)
                    save(path, data)
                    print(name, variant, setting, result.get("error", result.get("message")), flush=True)
                    if data["kind"] == "B" and variant == "patched":
                        ref = data["baseline"][setting][len(records[setting]) - 1]
                        if ("error" not in ref and "error" not in result
                                and (ref | {"elapsed": 0}) != (result | {"elapsed": 0})):
                            raise RuntimeError(f"Bounded results differ: {name} {setting}")
                code = proc.wait(timeout=30)
            finally:
                if proc.poll() is None:
                    proc.kill()
        if code == -signal.SIGALRM:
            if not pending:
                print(name, variant, "exit timeout after saving results")
                return
            if ready:
                records[pending.pop(0)].append({"error": "solve timeout"})
            else:
                for setting in pending:
                    records[setting].append({"error": "import timeout"})
                pending.clear()
            print(name, variant, "timeout", flush=True)
            save(path, data)
        elif code or pending:
            raise RuntimeError(f"{name} {variant} stopped ({code}), saved results retained")


def main(names, overwrite, repeats):
    inventory = json.loads((DATA / "problems.json").read_text())
    problems = {k: v for k, v in inventory.items() if "error" not in v}
    unknown = set(names) - problems.keys()
    if unknown:
        raise ValueError(f"Not prepared: {sorted(unknown)}")
    directory = DATA / "cutest"
    directory.mkdir(exist_ok=True)
    for name in dict.fromkeys(names or problems):
        row = problems[name]
        path = directory / f"{name}.json"
        if path.exists() and not overwrite:
            data = json.loads(path.read_text())
            if repeats is not None and repeats != data["repeats"]:
                raise ValueError(f"{name}: use --overwrite to change repeats")
        else:
            data = {"digest": row["digest"], "n": row["n"], "kind": row["kind"], "repeats": repeats or 1}
            for v in VARIANTS:
                data[v] = {s: [] for s in SETTINGS}
        if data["digest"] != row["digest"]:
            raise ValueError(f"Problem changed: {name}")
        for v in VARIANTS:
            run(path, data, v)


if __name__ == "__main__":
    worker(*sys.argv[1:])
