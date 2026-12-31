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

from .common import DATA, RESULTS, VARIANTS

LABELS = {"default": "Default", "ftol0": "ftol = 0", "maxcor1": "maxcor = 1"}
COLORS = ("#146493", "#bf501c")
FIELDS = ["success", "status", "message", "nit", "nfev", "njev", "fun", "grad_inf", "projected_grad_inf", "elapsed"]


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


def compare(name, problem, setting, data):
    row = {"name": name, "classification": problem["classification"], "kind": problem["kind"],
               "n": problem["n"], "setting": setting, "comparable": True}
    a, b = [reduce_runs(data.get(v, {}).get(setting, []), data.get("repeats", 1))
            for v in VARIANTS]
    for variant, run in zip(VARIANTS, (a, b)):
        error = run.get("error", "")
        if not error and (not all(math.isfinite(run[k]) for k in FIELDS[3:]) or run["elapsed"] <= 0):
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


def collect(problems):
    for name, p in problems.items():
        if "error" in p:
            continue
        path = DATA / "cutest" / (name + ".json")
        data = json.loads(path.read_text()) if path.exists() else {}
        if data and (data["kind"] != p["kind"] or data["n"] != p["n"] or data["repeats"] < 1):
            raise ValueError(f"Check {path}")
        for key in LABELS:
            yield compare(name, p, key, data)


def style(ax):
    ax.grid(axis="y", color="#dae2e8", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#b3c1ca")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())


def quadratics(raw, config, lines):
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    style(ax)
    ax.set_xscale("log")
    ax.axhline(1, color="#627384", ls="--", lw=1)
    lines += ["| Quadratic | n | Repeats | Baseline (s) | Patched (s) | Time ratio |",
              "|---|---:|---:|---:|---:|---:|"]
    for family, color, marker in zip(config["iterations"], COLORS, ("o", "s")):
        label = family.replace("_", "-").capitalize()
        points = []
        for n in config["dimensions"]:
            runs = [r for r in raw if r["family"] == family and r["n"] == n]
            times = [[r["seconds"] for r in runs if r["variant"] == v] for v in VARIANTS]
            if any(len(t) != config["repeats"] for t in times):
                continue
            a, b = map(median, times)
            points.append((n, a/b))
            lines.append(f"| {label} | {n:,} | {len(times[0])} | {a:.6g} | {b:.6g} | {a/b:.3f}× |")
        if points:
            ax.plot(*zip(*points), marker=marker, color=color, ms=4, label=label)
    if not ax.lines[1:]:
        plt.close(fig)
        return
    ax.set(title="Unconstrained quadratics  /  fixed iteration counts",
           xlabel="Variables", ylabel="Baseline time / patched time")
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
        if not both:
            ax.set_xlim(1, 10)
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


def main():
    meta = json.loads((DATA / "metadata.json").read_text())
    if list(meta["settings"]) != list(LABELS):
        raise ValueError("Unexpected CUTEst settings")
    RESULTS.mkdir(exist_ok=True)
    inventory = DATA / "problems.json"
    problems = json.loads(inventory.read_text()) if inventory.exists() else {}
    rows = list(collect(problems))
    lines = ["| Bounds | Setting | Comparable | Excluded | Both | Baseline only | Patched only | Neither | Identical |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    groups = {}
    for kind in ("U", "B"):
        for key, title in LABELS.items():
            all_pairs = [r for r in rows if r["kind"] == kind and r["setting"] == key]
            pairs = groups[kind, key] = [r for r in all_pairs if r["comparable"]]
            counts = [sum((r["baseline_success"], r["patched_success"]) == pair for r in pairs)
                      for pair in ((True, True), (True, False), (False, True), (False, False))]
            lines.append(f"| {kind} | {title} | {len(pairs)} | {len(all_pairs)-len(pairs)} | "
                         + " | ".join(map(str, counts)) + f" | {sum(r['exact'] for r in pairs)} |")
    lines += ["", "| Bounds | Setting | Median speedup (pairs) | n ≥ 1,000 | n ≥ 10,000 |",
              "|---|---|---:|---:|---:|"]
    for (kind, key), pairs in groups.items():
        times = [speed([r for r in pairs if r["n"] >= n]) for n in (1, 1000, 10000)]
        lines.append(f"| {kind} | {LABELS[key]} | " + " | ".join(times) + " |")
    lines += ["", "| U, joint successes | Δf threshold | Lower | Within | Higher |",
              "|---|---:|---:|---:|---:|"]
    for key, title in LABELS.items():
        delta = [r["delta_f_normalized"] for r in groups["U", key] if "speedup_both_success" in r]
        for eps in (1e-6, 1e-3, 1e-2):
            lower, higher = sum(x < -eps for x in delta), sum(x > eps for x in delta)
            lines.append(f"| {title} | {eps:g} | {lower} | {len(delta)-lower-higher} | {higher} |")
    if any(groups.values()):
        plot_cutest(groups)
    else:
        (RESULTS / "cutest.png").unlink(missing_ok=True)
    with (RESULTS / "comparison.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, dict.fromkeys(k for r in rows for k in r), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "quadratics.png").unlink(missing_ok=True)
    path = DATA / "quadratics.json"
    if path.exists():
        lines.append("")
        quadratics(json.loads(path.read_text()), meta["quadratics"], lines)
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
