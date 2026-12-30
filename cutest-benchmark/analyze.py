"""Regenerate the paired CUTEst comparison, figures and report from saved results."""

import csv
import json
import math
from bisect import bisect_right
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

from benchmark import OUTPUT, ROOT, SETTINGS, VARIANTS, digest

RESULTS = ROOT / "results"
LABELS = {"default": "Default", "ftol0": "ftol = 0", "maxcor1": "maxcor = 1"}
COLORS = ("#146493", "#bf501c")
FIELDS = "success status message nit nfev njev fun grad_inf projected_grad_inf elapsed".split()


def reduce_runs(runs, repeats):
    """Give each problem one vote. Only timing may differ across repeats."""
    if len(runs) > repeats:
        raise ValueError("Too many samples")
    if len(runs) != repeats:
        return {"error": "incomplete" if runs else "missing"}
    if len(runs) == 1:
        return runs[0]
    errors = sorted({r["error"] for r in runs if "error" in r})
    if errors:
        return {"error": ", ".join(errors)}
    if any((r | {"elapsed": 0}) != (runs[0] | {"elapsed": 0}) for r in runs):
        return {"error": "inconsistent repeats"}
    return runs[0] | {"elapsed": median(r["elapsed"] for r in runs)}


def compare(problem, setting, data):
    row = {k: problem[k] for k in ("name", "classification")}
    row.update(kind=problem["effective_problem_type"], n=int(problem["n"]),
               setting=setting, comparable=True)
    a, b = [reduce_runs(data.get(v, {}).get(setting, []), data.get("repeats", 1))
            for v in VARIANTS]
    for variant, run in zip(VARIANTS, (a, b)):
        error = run.get("error", "")
        if not error:
            if not all(math.isfinite(run[k]) for k in FIELDS[3:]) or run["elapsed"] <= 0:
                error = "invalid measurement"
        if error:
            row["comparable"] = False
        row[variant + "_error"] = error
        for k in FIELDS:
            row[variant + "_" + k] = run.get(k)
    if row["comparable"]:
        row.update(delta_f_normalized=(b["fun"] - a["fun"]) / max(1, abs(a["fun"]), abs(b["fun"])),
                   same_x=a["x_hash"] == b["x_hash"], same_grad=a["grad_hash"] == b["grad_hash"],
                   delta_nfev=b["nfev"] - a["nfev"], delta_nit=b["nit"] - a["nit"],
                   exact=(a | {"elapsed": 0}) == (b | {"elapsed": 0}))
        if a["success"] and b["success"]:
            row["speedup_both_success"] = a["elapsed"] / b["elapsed"]
    return row


def collect(problems, directory, revision, patch):
    rows = []
    seen = set()
    for p in problems:
        if p["status"] != "ok":
            continue
        name = p["name"]
        if name in seen:
            raise ValueError(f"Duplicate problem: {name}")
        seen.add(name)
        path = directory / (name + ".json")
        data = {}
        if path.exists():
            data = json.loads(path.read_text())
            expected = dict(name=name, kind=p["effective_problem_type"], n=int(p["n"]),
                            settings=SETTINGS, revision=revision, patch_sha256=patch, blas_threads=1)
            if any(data.get(k) != v for k, v in expected.items()) or data["repeats"] < 1:
                raise ValueError(f"Check build, settings or problem metadata in {path}")
        rows.extend(compare(p, setting, data) for setting in SETTINGS)
    return rows


def style(ax):
    ax.grid(axis="y", color="#dae2e8", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#b3c1ca")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())


def quadratics(table):
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    style(ax)
    ax.set_xscale("log")
    ax.axhline(1, color="#627384", ls="--", lw=1)
    for family, label, color, marker in zip(("zero_chain", "diagonal"),
            ("Zero-chain · 300 iterations", "Diagonal · 100 iterations"), COLORS, ("o", "s")):
        points = sorted((int(r["n"]), float(r["ratio_of_medians"])) for r in table
                        if r["family"] == family and r["suite"] == "sep")
        ax.plot(*zip(*points), marker=marker, color=color, ms=4, label=label)
    ax.set(title="Unconstrained quadratics  /  fixed iteration counts",
           xlabel="Variables", ylabel="Baseline time / patched time", ylim=(0.85, None))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}×"))
    ax.legend(loc="upper right", frameon=False)
    fig.savefig(RESULTS / "quadratics.png", dpi=170)
    plt.close(fig)


def plot_cutest(groups):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharey="row", layout="constrained")
    fig.suptitle("CUTEst  /  unconstrained after removal of fixed variables", weight="bold")
    for col, (key, title) in enumerate(LABELS.items()):
        pairs = groups["U", key]
        both = [r for r in pairs if "speedup_both_success" in r]
        ax = axes[0, col]
        style(ax)
        ax.set_xscale("log")
        ax.set_yscale("log", base=2)
        ax.axhline(1, lw=1, ls="--", color="#49586a")
        ax.scatter([r["n"] for r in both], [r["speedup_both_success"] for r in both],
                   s=16, alpha=0.55, color=COLORS[0], linewidths=0)
        ax.set(title=f"{title}   ·   {len(both)} joint successes", xlabel="Variables")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}×"))
        ax = axes[1, col]
        style(ax)
        ax.set_xscale("log", base=2)
        ax.set(xlim=(1, 4), ylim=(0, 1.02), xlabel="Function evaluations / best successful count",
               title=f"{len(pairs)} comparable pairs")
        ax.set_xticks([1, 1.25, 1.5, 2, 3, 4], ["1", "1.25", "1.5", "2", "3", "4"])
        for variant, color, ls in zip(VARIANTS, COLORS, ("-", "--")):
            ratios = []
            for r in pairs:
                if r[variant + "_success"]:
                    best = min(r[v + "_nfev"] for v in VARIANTS if r[v + "_success"])
                    ratios.append(r[variant + "_nfev"] / best)
            ratios.sort()
            if pairs:
                thresholds = sorted({1, 4, *(x for x in ratios if x <= 4)})
                fractions = [bisect_right(ratios, t) / len(pairs) for t in thresholds]
                ax.step(thresholds, fractions, where="post", label=variant.capitalize(),
                        color=color, ls=ls, lw=2)
        if pairs and col == 0:
            ax.legend(frameon=False, loc="lower right")
    axes[0, 0].set_ylabel("Baseline time / patched time")
    axes[1, 0].set_ylabel("Fraction of comparable pairs solved")
    fig.savefig(RESULTS / "cutest.png", dpi=170)
    plt.close(fig)


def speed(rows):
    values = [r["speedup_both_success"] for r in rows if "speedup_both_success" in r]
    return f"{median(values):.3f}× ({len(values)})" if values else "—"


def report(rows, groups, revision, table):
    excluded = [r for r in rows if not r["comparable"]]
    pending = sum(any(r[v + "_error"] in ("missing", "incomplete") for v in VARIANTS)
                  for r in excluded)
    lines = [
        "# L-BFGS-B benchmark results", "",
        f"SciPy `{revision[:7]}` · OpenBLAS · one BLAS thread · [Methods](../README.md)", "",
        "## Fixed-iteration quadratics", "",
        "Each point is the baseline median divided by the patched median over five runs per build.",
        "Values above 1 favor the patch. These runs measure fixed workloads, not time to convergence.", "",
        "![Fixed-iteration speedups by dimension](quadratics.png)", "",
        "| Variables | Zero-chain | Diagonal |", "|---:|---:|---:|"]
    selected = {(int(r["n"]), r["family"]):float(r["ratio_of_medians"])
                for r in table if r["suite"] == "sep"}
    for n in sorted({n for n, _ in selected}):
        if n in (1000, 10000, 100000, 1000000):
            lines.append(f"| {n:,} | {selected[n,'zero_chain']:.2f}× | {selected[n,'diagonal']:.2f}× |")
    lines += ["", "[All dimensions and paired controls](quadratics.csv)", "",
              "## CUTEst" + (" · partial coverage" if pending else ""), "",
              f"{len(rows)-len(excluded):,} of {len(rows):,} problem–setting pairs are comparable. "
              f"{pending} have missing runs. {len(excluded)-pending} others have errors or invalid results.",
              "The counts include all finite solver returns, even when SciPy reports failure.", "",
              "| Bounds | Setting | Pairs | Both succeeded | Baseline only | Patched only | Both failed | Identical¹ |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (kind, key), q in groups.items():
        counts = [sum((r["baseline_success"], r["patched_success"]) == pair for r in q)
                  for pair in ((True, True), (True, False), (False, True), (False, False))]
        lines.append(f"| {kind} | {LABELS[key]} | {len(q)} | " + " | ".join(map(str, counts)) +
                     f" | {sum(r['exact'] for r in q)} |")
    lines += ["", "U includes X problems after removing fixed variables. B retains finite bounds.", "",
              "¹ All recorded solver outputs, including solution and gradient hashes, match except for elapsed time.", "",
              "### Unconstrained problems", "",
              "Top row: elapsed time ratios for joint successes. Timings are exploratory because jobs ran concurrently.",
              "Bottom row: fraction solved within a multiple of the better successful evaluation count. "
              "Failures stay in the denominator. The horizontal range ends at 4×.", "",
              "![Solve time ratios and function evaluation profiles](cutest.png)", "",
              "Median time ratios (number of joint successes in parentheses), with changes in function evaluations.", "",
              "| Setting | All sizes | n ≥ 1,000 | n ≥ 10,000 | Fewer | Same | More |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for key, title in LABELS.items():
        q = [r for r in groups["U", key] if "speedup_both_success" in r]
        times = [speed([r for r in q if r["n"] >= n]) for n in (1, 1000, 10000)]
        delta = [r["delta_nfev"] for r in q]
        lines.append(f"| {title} | " + " | ".join(times) +
                     f" | {sum(x < 0 for x in delta)} | {delta.count(0)} | {sum(x > 0 for x in delta)} |")
    lines += ["", "### Timing control and gradient quality", "",
              "B uses the original path in both builds. Its time ratios give context for timing noise. "
              "Gradient counts cover every comparable U pair, including unsuccessful returns.", "",
              "| Setting | B median time ratio (pairs) | Baseline ‖g‖∞ ≤ 1e−5 | Patched ‖g‖∞ ≤ 1e−5 |",
              "|---|---:|---:|---:|"]
    for key, title in LABELS.items():
        q = groups["U", key]
        counts = [sum(r[v+"_grad_inf"] <= 1e-5 for r in q) for v in VARIANTS]
        lines.append(f"| {title} | {speed(groups['B', key])} | {counts[0]} / {len(q)} | {counts[1]} / {len(q)} |")
    lines += ["", "### Changes in success status", ""]
    for key, title in LABELS.items():
        for v, other in (VARIANTS, VARIANTS[::-1]):
            names = [r["name"] for r in groups["U", key] if r[v+"_success"] and not r[other+"_success"]]
            lines.append(f"- {title}, {v} only — " + (", ".join(names) or "none"))
    lines += ["", "### Largest objective differences at default settings", "",
              "Joint unconstrained successes ranked by absolute normalized difference. "
              "Positive values mean a higher final objective with the patch.", "",
              "| Problem | Baseline f | Patched f | Δf / max(1, abs(f₀), abs(f₁)) | Baseline ‖g‖∞ | Patched ‖g‖∞ |",
              "|---|---:|---:|---:|---:|---:|"]
    default = [r for r in groups["U", "default"] if "speedup_both_success" in r]
    for r in sorted(default, key=lambda r: -abs(r["delta_f_normalized"]))[:5]:
        lines.append(f"| {r['name']} | {r['baseline_fun']:.7g} | {r['patched_fun']:.7g} | "
                     f"{r['delta_f_normalized']:+.4g} | {r['baseline_grad_inf']:.4g} | {r['patched_grad_inf']:.4g} |")
    if excluded:
        lines += ["", "### Excluded pairs", "", "| Problem | Setting | Baseline | Patched |",
                  "|---|---|---|---|"]
        for r in excluded:
            lines.append(f"| {r['name']} | {LABELS[r['setting']]} | {r['baseline_error'] or 'returned'} | "
                         f"{r['patched_error'] or 'returned'} |")
    lines += ["", "[All pairs](comparison.csv) · [Problem inventory](problems.csv)"]
    return "\n".join(lines) + "\n"


def main():
    meta = json.loads((RESULTS / "quadratics.json").read_text())["metadata"]
    revision = meta["baseline"]["revision"]
    patch = digest((ROOT / "unconstrained_two_loop.patch").read_bytes())
    if meta["patched"]["revision"] != revision or meta["patch"] != patch:
        raise ValueError("Quadratic results and patch must refer to the same builds")
    with (RESULTS / "problems.csv").open() as src:
        rows = collect(csv.DictReader(src), OUTPUT, revision, patch)
    with (RESULTS / "quadratics.csv").open() as src:
        table = list(csv.DictReader(src))
    groups = {(kind, key): [r for r in rows if r["comparable"] and
                            r["kind"] == kind and r["setting"] == key]
              for kind in ("U", "B") for key in SETTINGS}
    quadratics(table)
    plot_cutest(groups)
    (RESULTS / "summary.md").write_text(report(rows, groups, revision, table))
    with (RESULTS / "comparison.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, dict.fromkeys(k for r in rows for k in r), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
