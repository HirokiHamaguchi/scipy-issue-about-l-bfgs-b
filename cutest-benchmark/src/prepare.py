"""Check default U/X/B instances and populate the shared PyCUTEst cache."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .common import CACHE, DATA, RESULTS, VARIANTS, emit, invoke, metadata, save


def problem(name):
    import numpy as np
    import pycutest
    p = pycutest.import_problem(name, drop_fixed_variables=True)
    if p.m or not p.n or np.any(p.vartype):
        raise ValueError("Expected continuous variables and no general constraints")
    lb = np.where(p.bl <= -1e20, -np.inf, p.bl)
    ub = np.where(p.bu >= 1e20, np.inf, p.bu)
    if not (np.all(lb <= ub) and np.isfinite(p.x0).all()):
        raise ValueError("Invalid bounds or initial point")
    return p, lb, ub


def check(name):
    import numpy as np
    p, lb, ub = problem(name)
    kind = "B" if np.isfinite(lb).any() or np.isfinite(ub).any() else "U"
    x = np.clip(p.x0, lb, ub)
    digest = hashlib.sha256()
    for a in (p.x0, lb, ub):
        digest.update(a.tobytes())
    for point in ([x] if np.array_equal(x, p.x0) else [p.x0, x]):
        f, g = p.obj(point, gradient=True)
        if g.shape != (p.n,) or not np.isfinite(f) or not np.isfinite(g).all():
            raise ValueError("Invalid initial evaluation")
        digest.update(np.float64(f).tobytes())
        digest.update(g.tobytes())
    return {"n": p.n, "fixed": p.n_fixed, "kind": kind, "digest": digest.hexdigest()}


def main(clean):
    db = Path(os.environ["MASTSIF"]) / "CLASSF.DB"
    problems = {}
    for line in db.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1][1] in "UXB":
            problems[parts[0]] = "".join(parts[1:])
    if not problems:
        raise ValueError("No U/X/B problems found")
    info = metadata()
    if clean:
        for directory in (DATA, RESULTS):
            if directory.exists():
                shutil.rmtree(directory)
    DATA.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    meta = DATA / "metadata.json"
    if meta.exists() and json.loads(meta.read_text()) != info:
        raise ValueError("Existing metadata differs. Check before using --clean.")
    save(meta, info)
    path = DATA / "problems.json"
    rows = json.loads(path.read_text()) if path.exists() else {}
    for i, (name, classification) in enumerate(problems.items(), 1):
        if rows.get(name, {}).get("kind") and (CACHE / "pycutest_cache_holder" / name / "__init__.py").exists():
            continue
        print(f"{i}/{len(problems)} {name}", flush=True)
        try:
            a = invoke(VARIANTS[0], "prepare", name)
            if "error" not in a and a != invoke(VARIANTS[1], "prepare", name):
                raise RuntimeError(f"Initial evaluation differs for {name}")
        except subprocess.TimeoutExpired:
            a = {"error": "import timeout"}
        rows[name] = dict(classification=classification, **a)
        save(path, rows)
        if "error" in a:
            print(name, a["error"])


if __name__ == "__main__":
    try:
        emit(check(sys.argv[1]))
    except (ImportError, RuntimeError, ValueError, FloatingPointError) as exc:
        emit({"error": str(exc)})
