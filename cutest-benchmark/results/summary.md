# L-BFGS-B benchmark results

SciPy `2abb38d` · OpenBLAS · one BLAS thread · [Methods](../README.md)

## Fixed-iteration quadratics

Each point is the baseline median divided by the patched median over five runs per build.
Values above 1 favor the patch. These runs measure fixed workloads, not time to convergence.

![Fixed-iteration speedups by dimension](quadratics.png)

| Variables | Zero-chain | Diagonal |
|---:|---:|---:|
| 1,000 | 1.71× | 1.85× |
| 10,000 | 2.64× | 2.44× |
| 100,000 | 1.79× | 1.80× |
| 1,000,000 | 1.69× | 1.68× |

[All dimensions and paired controls](quadratics.csv)

## CUTEst · partial coverage

1,146 of 1,161 problem–setting pairs are comparable. 5 have missing runs. 10 others have errors or invalid results.
The counts include all finite solver returns, even when SciPy reports failure.

| Bounds | Setting | Pairs | Both succeeded | Baseline only | Patched only | Both failed | Identical¹ |
|---|---|---:|---:|---:|---:|---:|---:|
| U | Default | 256 | 243 | 0 | 1 | 12 | 29 |
| U | ftol = 0 | 255 | 202 | 5 | 12 | 36 | 24 |
| U | maxcor = 1 | 254 | 226 | 2 | 2 | 24 | 22 |
| B | Default | 127 | 122 | 0 | 0 | 5 | 127 |
| B | ftol = 0 | 127 | 112 | 0 | 0 | 15 | 127 |
| B | maxcor = 1 | 127 | 119 | 0 | 0 | 8 | 127 |

U includes X problems after removing fixed variables. B retains finite bounds.

¹ All recorded solver outputs, including solution and gradient hashes, match except for elapsed time.

### Unconstrained problems

Top row: elapsed time ratios for joint successes. Timings are exploratory because jobs ran concurrently.
Bottom row: fraction solved within a multiple of the better successful evaluation count. Failures stay in the denominator. The horizontal range ends at 4×.

![Solve time ratios and function evaluation profiles](cutest.png)

Median time ratios (number of joint successes in parentheses), with changes in function evaluations.

| Setting | All sizes | n ≥ 1,000 | n ≥ 10,000 | Fewer | Same | More |
|---|---:|---:|---:|---:|---:|---:|
| Default | 1.104× (243) | 1.228× (96) | 1.325× (16) | 50 | 142 | 51 |
| ftol = 0 | 1.097× (202) | 1.309× (80) | 1.299× (12) | 35 | 122 | 45 |
| maxcor = 1 | 0.991× (226) | 0.998× (92) | 1.096× (16) | 63 | 108 | 55 |

### Timing control and gradient quality

B uses the original path in both builds. Its time ratios give context for timing noise. Gradient counts cover every comparable U pair, including unsuccessful returns.

| Setting | B median time ratio (pairs) | Baseline ‖g‖∞ ≤ 1e−5 | Patched ‖g‖∞ ≤ 1e−5 |
|---|---:|---:|---:|
| Default | 0.949× (122) | 82 / 256 | 82 / 256 |
| ftol = 0 | 0.929× (112) | 185 / 255 | 188 / 255 |
| maxcor = 1 | 0.966× (119) | 57 / 254 | 52 / 254 |

### Changes in success status

- Default, baseline only — none
- Default, patched only — BA-L49LS
- ftol = 0, baseline only — GAUSS3LS, PALMER2C, PALMER4C, SINQUAD, VESUVIOLS
- ftol = 0, patched only — ARGLINB, BA-L49LS, CRAGGLVY, FBRAIN3LS, LUKSAN13LS, MEYER3, MISRA1ALS, ROSZMAN1LS, SSBRYBND, THURBERLS, VESUVIALS, VESUVIOULS
- maxcor = 1, baseline only — DMN37142LS, PENALTY3
- maxcor = 1, patched only — PALMER7C, RAT42LS

### Largest objective differences at default settings

Joint unconstrained successes ranked by absolute normalized difference. Positive values mean a higher final objective with the patch.

| Problem | Baseline f | Patched f | Δf / max(1, abs(f₀), abs(f₁)) | Baseline ‖g‖∞ | Patched ‖g‖∞ |
|---|---:|---:|---:|---:|---:|
| VIBRBEAM | 0.3820177 | 3.805847 | +0.8996 | 4.018 | 29.59 |
| PALMER7C | 4.320794 | 5.387168 | +0.1979 | 0.004663 | 0.02678 |
| CHAINWOO | 996.194 | 1067.122 | +0.06647 | 0.0183 | 0.01224 |
| BA-L21LS | 2302984 | 2158058 | -0.06293 | 1.305e+06 | 4.765e+06 |
| INDEFM | -9502432 | -9849059 | -0.03519 | 37.71 | 39.39 |

### Excluded pairs

| Problem | Setting | Baseline | Patched |
|---|---|---|---|
| BA-L16LS | Default | solve timeout | missing |
| BA-L16LS | ftol = 0 | missing | missing |
| BA-L16LS | maxcor = 1 | missing | missing |
| BA-L21LS | ftol = 0 | returned | missing |
| BA-L21LS | maxcor = 1 | returned | missing |
| BA-L52LS | Default | import timeout | import timeout |
| BA-L52LS | ftol = 0 | import timeout | import timeout |
| BA-L52LS | maxcor = 1 | import timeout | import timeout |
| GRIDGENA | Default | nonfinite | nonfinite |
| GRIDGENA | ftol = 0 | nonfinite | nonfinite |
| GRIDGENA | maxcor = 1 | nonfinite | nonfinite |
| INDEF | maxcor = 1 | nonfinite | nonfinite |
| NELSONLS | maxcor = 1 | nonfinite | returned |
| STRATEC | Default | nonfinite | returned |
| STRATEC | ftol = 0 | nonfinite | returned |

[All pairs](comparison.csv) · [Problem inventory](problems.csv)
