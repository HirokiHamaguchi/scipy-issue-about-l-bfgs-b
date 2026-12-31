# Reproducing the benchmarks

Run from `cutest-benchmark/` on Ubuntu 24.04 (WSL). Install uv, the
[SciPy build dependencies](https://docs.scipy.org/doc/scipy/building/index.html)
(GCC 13.3, OpenBLAS 0.3.26) and [linux-cutest](https://github.com/abelsiqueira/linux-cutest)
0.4.2 (CUTEst 2.0.2, SIFDecode 2.0.1, MASTSIF v0.5).

## Fresh builds

```bash
mkdir -p tmp
git clone https://github.com/scipy/scipy.git tmp/baseline
git -C tmp/baseline checkout --detach 2abb38d46c506749707cc1f00302f8106f9c3eb9
git -C tmp/baseline submodule update --init --recursive
cp -a tmp/baseline tmp/patched
patch --fuzz=0 -d tmp/patched -p1 < unconstrained_two_loop.patch

uv venv --python 3.14.11 tmp/scipy-env
source tmp/scipy-env/bin/activate
(cd tmp/baseline && uv pip install --group dev numpy==2.5.5 threadpoolctl==3.8.0 matplotlib==3.11.2 setuptools==84.2.1)
uv pip install --no-deps pycutest==1.8.2
for build in baseline patched; do
    (cd "tmp/$build" && spin build && spin test --no-build -t scipy.optimize -- -x) || break
done
```

## Local workflow

```bash
source tmp/scipy-env/bin/activate
source ~/linux-cutest/cutest_env.bashrc
python main.py prepare
python main.py validate
python main.py cutest
python main.py quadratics
python main.py analyze
```

- `prepare --clean` deletes **both benchmark/ and results/** before preparing again. Builds and the PyCUTEst cache in `tmp/` survive. See `benchmark/metadata.json` for the environment and settings, and `benchmark/problems.json` for preparation failures.
- Runs are serial with default BLAS threading. CUTEst uses default U/X/B instances, drops fixed variables and groups by remaining finite bounds. Each build runs defaults, only `ftol=0`, then only `maxcor=1`. Timing includes callbacks and excludes loading.
- Rerun `cutest` or `quadratics` to resume. CUTEst saves each solve, including errors and timeouts. To replace all settings for one problem, use `python main.py cutest ROSENBR --overwrite --repeats 3` (normally one solve).
- Quadratics use 19 problem sizes. Each run warms up for five iterations. Build order alternates across five rounds.
- `analyze` needs only Python, Matplotlib and the saved JSON. It writes tables, CSV and figures under `results/`. Partial runs are supported.

Time ratios are baseline / patched median times. CUTEst reports their median over joint successes. Incomplete, invalid or numerically inconsistent repeats are excluded. “Identical” ignores time. Δf is (patched − baseline) / max(1, |baseline|, |patched|). The evaluation profile counts successes relative to the best successful evaluation count, divided by all comparable pairs.
