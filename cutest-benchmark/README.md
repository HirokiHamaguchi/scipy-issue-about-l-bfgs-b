# Two-loop recursion in SciPy L-BFGS-B

[Results and figures](results/summary.md) · [Per-problem comparisons](results/comparison.csv) · [Patch](unconstrained_two_loop.patch) · [PR preparation notes (Japanese)](PR_NOTES.md)

## Regenerate the report

Run from this directory with Python 3.14 and Matplotlib. With the existing uv environment, use

```bash
tmp/scipy-env/bin/python analyze.py
```

[analyze.py](analyze.py) reads [the inventory](results/problems.csv), [per-problem JSON](benchmark/), and the [quadratic measurements](results/quadratics.json) and [summary](results/quadratics.csv).
It replaces `results/comparison.csv`, `results/summary.md`, `results/quadratics.png` and `results/cutest.png`. It does not start a solver or need CUTEst installed.
The script checks the SciPy revision, patch hash, settings, thread count and problem metadata before combining results.

## Builds and tests

Two independent full `spin build` builds of [SciPy 2abb38d](https://github.com/scipy/scipy/tree/2abb38d46c506749707cc1f00302f8106f9c3eb9) differed only in `scipy/optimize/src/lbfgsb.c`.
The machine ran Ubuntu 24.04 under WSL on an AMD Ryzen 7 7735HS, with GCC 13.3, Python 3.14.11, NumPy 2.5.5 and SciPy linked to OpenBLAS 0.3.26. Both NumPy and SciPy used one BLAS thread during measurement.

On both builds, `spin test --no-build -t scipy.optimize -- -x` reported 3,637 passed, 404 skipped, 7 deselected, 13 xfailed and 5 xpassed. Slow tests were excluded.
[Local checks](validate.py) also exercised history wraparound, a skipped curvature update and a line-search restart.

## Fixed workloads

[quadratics.py](quadratics.py) runs the two builds sequentially on CPU 2 with separate processes. The workloads have `maxcor=10`, `ftol=gtol=0` and limits of 300 iterations for zero-chain and 100 for diagonal. The timer covers the entire solve, including Python callbacks. All measured solves reached their iteration limit.

- `sep` uses the [September functions](../profiling-and-benchmarking/benchmark_lbfgsb.py) at 19 dimensions. The plot uses the ratio of the two median times, five runs per build.
- `nov` follows the [November protocol](../patch-development/README.md) for the two unconstrained problems at three dimensions. It includes the extra vector subtractions in the diagonal objective and gradient. Each of 12 rounds includes baseline, patched and a second baseline. Use the median of paired ratios. The baseline-to-baseline medians ranged from 0.956× to 1.011×.

Both series measure the current full builds. The labels refer to workload definitions.

## CUTEst

[prepare.py](prepare.py) checked 240 U, 19 X and 128 B problems in MASTSIF v0.5 with CUTEst 2.0.2 and PyCUTEst 1.8.2. PyCUTEst drops fixed variables. Bounds at the CUTEst infinity sentinels are converted to infinities. This leaves 259 unconstrained problems and 128 with finite bounds.

[benchmark.py](benchmark.py) passes the default SIF starting point to `minimize(method="L-BFGS-B", jac=True)`. SciPy clips it to the bounds when needed. The three settings use defaults, only `ftol=0`, or only `maxcor=1`. A successful return is SciPy's `success` flag. Function reduction can trigger success even with a large gradient.

The two builds run in separate processes, baseline first, with up to eight problems in parallel. Timings include objective and gradient evaluation and exclude problem loading. The initial 15 problems use the same protocol and files as the remaining problems. Timing variation on the unchanged bounded path is a useful caution when interpreting the wall times.

Each problem and setting contributes one pair. Comparisons require complete records on both sides. Nonfinite results, errors and timeouts appear separately. Ordinary unsuccessful solver returns remain in the success counts and evaluation profiles. For repeated solves the script takes the median time only if all recorded numerical results agree within each build. Time ratios use joint successes, so the sample can differ across settings.

### Resume measurements in the existing workspace

```bash
source tmp/scipy-env/bin/activate
source ~/linux-cutest/cutest_env.bashrc
python benchmark.py --jobs 8
python analyze.py
```

The runner fills missing solves. Saved failures and timeouts count as completed attempts. To retry selected problems, use `python benchmark.py NAME --overwrite`, which replaces all settings for those names. Check the 1,800-second per-stage timeout before retrying large cases. Re-run `python analyze.py` after changes.
