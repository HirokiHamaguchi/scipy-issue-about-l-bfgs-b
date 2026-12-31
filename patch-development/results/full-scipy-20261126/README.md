# Complete SciPy builds on November 26, 2026

Two complete builds of [SciPy `23c62b9`](https://github.com/scipy/scipy/tree/23c62b952e710e15cedffa4221aaafc49deca0e9) used the same build options on WSL2.
Only the second build included the [November patch](../../unconstrained_two_loop.patch).
Both ran with Python 3.13.7, NumPy 2.3.2 and OpenBLAS 0.3.30 on logical CPU 0 with one BLAS thread.
The workers checked the loaded SciPy paths, source revisions and extension hashes before validation and timing.

## Timings

Each cell gives the median of 12 paired wall-time ratios (baseline divided by patched).
Values above one favor the patch.
The 540 solves include the baseline, the patched build and a repeat of the baseline as a control.
The zero-chain problem used 300 iterations and the other problems used 100, with `maxcor=10` and `ftol=gtol=0`.

| Problem | 1,000 variables | 10,000 variables | 100,000 variables |
| --- | ---: | ---: | ---: |
| Zero-chain | 1.86 | 1.78 | 1.43 |
| Diagonal | 1.89 | 1.77 | 1.45 |
| Wide finite bounds | 0.94 | 0.99 | 1.00 |
| Later bound activation | 1.03 | 0.97 | 1.02 |
| Mixed active/free | 1.02 | 1.02 | 1.01 |

Every unconstrained round favored the patch, with a minimum ratio of about 1.18.
The bounded medians ranged from 0.94 to 1.03, within the control range of 0.91 to 1.04.
Individual ratios ranged from about 0.71 to 1.41 for bounded problems and 0.72 to 1.33 for the control.
The variation leaves small bounded-case slowdowns unresolved.
The bootstrap intervals describe the sampled rounds and give no worst-case guarantee.

## Validation

Three objective and bounds tests passed, along with 148 dense inverse-BFGS reference cases and two numerical edge cases.
The maximum absolute error against the dense reference was $6.66 \times 10^{-15}$.
Of 72 paired solver cases, all 48 bounded cases had identical results and diagnostics across builds.
Floating-point differences can change the unconstrained iteration path.

Each build ran 54 analytic-optimum solves.
The largest solution error was $6.47 \times 10^{-7}$ and the largest projected-gradient infinity norm was $9.28 \times 10^{-9}$.
First-iteration, infinite-bound and fixed-coordinate probes passed, as did five upstream SciPy tests per build.
This experiment excluded forced memory resets, the full SciPy test suite, other BLAS configurations and CUTEst.

## Original records

The archived files retain the local paths and package versions from the run.
The [historical scripts](https://github.com/HirokiHamaguchi/scipy-issue-about-l-bfgs-b/tree/298b857b6b5c0a1dfb7dfad68bddc121bd60cef6/profiling-and-benchmarking) used the former directory layout.
The local validation command also used `pytest -x` to stop on the first failure.

- [Build metadata](build.json) includes source and binary hashes, compiler settings and commands.
- [Validation records](validation.json) cover the numerical checks and upstream tests.
- [Raw timings](benchmark.json) include the run order and runtime metadata.
- [CSV](summary.csv) and [JSON](summary.json) summaries include paired ratios, bootstrap intervals and numerical outcomes.

The [C-extension experiment](../c-core-20261126/summary.csv) used an older Python driver and has its own timing records.
