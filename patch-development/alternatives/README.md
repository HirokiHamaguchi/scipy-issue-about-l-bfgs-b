# Comparing three L-BFGS-B shortcuts

The November 25–26, 2026 experiments asked whether the two-loop recursion should also run on bounded problems when all variables are free.
The unconstrained prototype was fastest on all four unbounded workloads in the main comparison.
Extending the shortcut helped on problems with wide bounds, but required extra bookkeeping when a bound became active.
The [November revision](../unconstrained_two_loop.patch) therefore kept the narrower scope and simplified the prototype.

## Reconstructed patches

Each patch applies independently to [SciPy `808b5af`](https://github.com/scipy/scipy/blob/808b5af948c418c105d0734284cfc88084d24db1/scipy/optimize/src/lbfgsb.c).
All three require at least one stored correction pair.

| Patch | When it runs | Change to the subspace calculation |
| --- | --- | --- |
| [Unconstrained](unconstrained.patch) | No finite bounds | Compute the trial point directly and skip `formk`, `cmprlb` and `subsm`. |
| [Subsm only](subsm_only.patch) | `nfree == n` | Keep `formk` and `cmprlb` and use the two-loop recursion inside `subsm`. |
| [Full free](full_free.patch) | `nfree == n` | Also skip `formk` and `cmprlb` and rebuild cached information when the free set shrinks. |

The patches and rounded tables were reconstructed from the November Codex session.
The session recorded the last patch as a change to the second one.
Combining those changes produced the standalone patch above.
The SHA-256 hashes of the resulting `lbfgsb.c` files match the original experiment records.

| Patch | SHA-256 of the patched source |
| --- | --- |
| Unconstrained | `013200e1a30d351b2500b4f9b8cee6388459bf27809a1f72c92e7fba7bfea43f` |
| Subsm only | `e1426fdcac4752616f44c00ddcddbd877194c8efc1dc13fb4e6f8e2969f4c866` |
| Full free | `539e3dac3ee18d817ec45d22ebcb2acd737e2c6f6173fcdb803a71af2c6c41b2` |

## Main comparison

The [paired speedups](results/comparison.csv) use a common Python wrapper, compiler and BLAS library, with CPU affinity fixed and one BLAS thread.
The zero-chain problem ran for 300 iterations and the other problems ran for 100.
Each speedup is the median of 12 paired wall-time ratios, with unmodified SciPy as the numerator unless the column names another reference.
Values above one favor the patch.
The direct comparison of full free against subsm only uses the paired times from those two runs.
Blank cells indicate comparisons that were absent from the table.

| Unconstrained problem | Variables | Unconstrained | Subsm only | Full free |
| --- | ---: | ---: | ---: | ---: |
| Zero-chain | 10,000 | 2.04× | 1.24× | 1.71× |
| Diagonal | 10,000 | 1.96× | 1.32× | 1.79× |
| Zero-chain | 100,000 | 1.19× | 1.00× | 1.15× |
| Diagonal | 100,000 | 1.26× | 0.94× | 1.08× |

## Follow-up on bounded problems

The [follow-up comparison](results/constrained_comparison.csv) covered six conditions with 60 repetitions per condition across six sessions.
It reports median percentage changes in elapsed time relative to unmodified SciPy, so negative values indicate faster solves.
With wide bounds, full free reduced median time by 27.2% at 10,000 variables and 19.2% at 100,000.
When bounds became active later, the reductions were 14.0% and 6.2%.

With some coordinates active from the start, the initial slowdown for full free did not consistently recur.
For 10,000 variables the follow-up estimate was +0.7%, with an estimated range of −5.4% to +7.1% allowing for variation across sessions.
The tests did not cover frequent transitions between fully and partially free sets.
These measurements cannot rank the patches by worst-case runtime.

Only summary values survive in these CSV files.
The [complete SciPy build records](../results/full-scipy-20261126/README.md) contain raw timings for a separate experiment with the final November revision.
