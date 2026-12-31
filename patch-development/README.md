# Two-loop recursion for unconstrained L-BFGS-B

The [November patch](unconstrained_two_loop.patch) uses the standard L-BFGS two-loop recursion when there are no bounds and at least one correction pair is available.
It skips `formk`, `cmprlb` and `subsm` in that case and leaves the line search unchanged.

The [September prototype](../profiling-and-benchmarking/unconstrained_two_loop.patch) introduced a helper function for the recursion.
The November revision puts the recursion in `mainlb` and computes the trial point in one loop instead of two BLAS calls.

The [comparison of three alternatives](alternatives/README.md) explains why the November revision limits the shortcut to unconstrained problems.

## Experiments on November 26, 2026

The [complete SciPy builds](results/full-scipy-20261126/README.md) gave median speedups of 1.43× to 1.89× on unconstrained problems across 540 timed solves covering five problem families.
The table below reports a separate experiment with the C extensions.

### C extensions

The [experiment scripts](https://github.com/HirokiHamaguchi/scipy-issue-about-l-bfgs-b/tree/bb9232de665ac0029766db8f05fe8b088e88b938/profiling-and-benchmarking) compared the November patch with unmodified [SciPy `23c62b9`](https://github.com/scipy/scipy/blob/23c62b952e710e15cedffa4221aaafc49deca0e9/scipy/optimize/src/lbfgsb.c).
Both [C extensions](results/c-core-20261126/build.json) ran with the same older SciPy Python driver and one OpenBLAS thread.
The experiment measured fixed iteration counts on synthetic problems and did not include full SciPy builds or CUTEst.

Each entry is the median of 12 paired wall-time ratios (baseline divided by patched).

| Problem | Iterations | n = 1,000 | n = 10,000 | n = 100,000 |
| --- | ---: | ---: | ---: | ---: |
| Zero-chain quadratic | 300 | 1.91× | 1.84× | 1.19× |
| Diagonal quadratic | 100 | 2.01× | 1.80× | 1.24× |

The [full results](results/c-core-20261126/summary.csv) also include three bound-constrained problems and a control that timed the baseline against itself.
The [raw timings](results/c-core-20261126/benchmark.json) and [numerical checks](results/c-core-20261126/validation.json) are available for each experiment.
