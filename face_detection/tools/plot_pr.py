#!/usr/bin/env python3
"""Compare evaluation results: precision-recall curves plus a table of score differences.

Results live in results/<version>/<dataset>/<model>/metrics.json (written by eval.py).
Give two of --version, --dataset and --model; the script compares across the third:

    1. --version baseline_v0 --dataset widerface   models on one test set
    2. --version baseline_v0 --model mobilenet025  one model on several test sets
    3. --dataset widerface --model mobilenet025    versions of one model (baseline_v0 first)

When every result uses the same dataset, there is one panel per setting (Easy, Medium,
Hard). When datasets differ (case 2), there is one "all faces" panel: the Hard setting,
which grades every face that is not ignored. Each curve is marked with a circle at its
best-F1 threshold and a square at the operating confidence used by eval.py.

The table lists AP50, AP75, mAP, P, R and F1, each with its difference from the first
entry in percentage points (pp). Example: AP50 0.912 vs 0.888 is +2.4 pp.

Run from face_detection/:
    python tools/plot_pr.py --version baseline_v0 --dataset widerface
    -> results/plots/baseline_v0_widerface.png
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no display window needed
import matplotlib.pyplot as plt

RESULTS = Path("results")
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4, fixed order
METRICS = ["ap50", "ap75", "map", "precision", "recall", "f1"]  # table columns


def version_key(v: str):
    """Sort key that puts baseline_v0 first, then v1, v2, ..., v10 in numeric order."""
    return (not v.startswith("baseline"), [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", v)])


def find_results(version, dataset, model):
    """Finds the metrics.json files that match the two fixed parts.

    Args:
        version: Fixed version, or None if versions are compared.
        dataset: Fixed dataset, or None if datasets are compared.
        model: Fixed model, or None if models are compared.

    Returns:
        A list of (label, metrics dict) pairs, where label is the part being compared.

    Raises:
        SystemExit: If not exactly two parts are given, or nothing matches.
    """
    parts = [version, dataset, model]
    if sum(p is not None for p in parts) != 2:
        raise SystemExit("give exactly two of --version, --dataset, --model")
    pattern = "/".join(p if p is not None else "*" for p in parts) + "/metrics.json"
    vary = parts.index(None)  # 0 version, 1 dataset, 2 model
    found = {f.relative_to(RESULTS).parts[vary]: f for f in RESULTS.glob(pattern)}
    if not found:
        raise SystemExit(f"no results match {RESULTS / pattern}")
    if len(found) > len(COLORS):
        raise SystemExit(f"{len(found)} results found, at most {len(COLORS)} fit one plot: {sorted(found)}")
    labels = sorted(found, key=version_key) if vary == 0 else sorted(found)
    return [(lab, json.loads(found[lab].read_text())) for lab in labels]


def row(setting: dict) -> dict:
    """Picks the table values from one setting of metrics.json (P/R/F1 at the operating confidence)."""
    o = setting["at_conf_op"]
    return {"ap50": setting["ap50"], "ap75": setting["ap75"], "map": setting["map"], **{k: o[k] for k in METRICS[3:]}}


def print_table(entries, settings):
    """Prints each setting's scores, with differences from the first entry in pp."""
    for s in settings:
        title = "all faces (hard)" if len(settings) == 1 and s == "hard" else s
        print(f"\n{title:16}" + "".join(f"{m:>18}" for m in METRICS))
        ref = row(entries[0][1]["settings"][s])
        for i, (lab, m) in enumerate(entries):
            r = row(m["settings"][s])
            cells = [f"{r[k]:.3f}" + ("" if i == 0 else f" ({(r[k] - ref[k]) * 100:+.1f} pp)") for k in METRICS]
            print(f"{lab:16}" + "".join(f"{c:>18}" for c in cells))
    print(f"\n(pp = percentage points vs {entries[0][0]}; P/R/F1 at the operating confidence, IoU 0.5)")


def plot(entries, settings, title, out):
    """Draws one PR-curve panel per setting and saves the figure to out."""
    width = max(4.4 * len(settings), 8.5)  # a single panel still needs room for the title
    fig, axes = plt.subplots(1, len(settings), figsize=(width, 4.3), sharey=True, facecolor="#fcfcfb")
    axes = [axes] if len(settings) == 1 else axes
    for ax, s in zip(axes, settings):
        ax.set_facecolor("#fcfcfb")
        for c, (lab, m) in zip(COLORS, entries):  # one curve per result
            r = m["settings"][s]
            ax.plot(
                r["pr_curve"]["recall"],
                r["pr_curve"]["precision"],
                color=c,
                lw=2,
                label=f"{lab}  AP50 {r['ap50'] * 100:.1f}",
            )
            b, o = r["best_f1"], r["at_conf_op"]
            ax.plot(b["recall"], b["precision"], "o", ms=8, color=c, mec="#fcfcfb", mew=2)  # circle: best-F1 point
            ax.plot(o["recall"], o["precision"], "s", ms=8, color=c, mec="#fcfcfb", mew=2)  # square: operating point
        # Panel styling.
        name = "All faces (Hard)" if len(settings) == 1 and s == "hard" else s.capitalize()
        ax.set_title(name, loc="left", fontsize=12, color="#1f1f1e")
        ax.set_xlabel("Recall", color="#55554f")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.grid(color="#e6e5e0", lw=0.8)
        ax.tick_params(colors="#55554f", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.legend(frameon=False, loc="lower left", fontsize=9)
    axes[0].set_ylabel("Precision", color="#55554f")
    conf = entries[0][1]["settings"][settings[0]]["at_conf_op"]["conf"]
    fig.suptitle(
        f"{title} — precision vs recall at IoU 0.5   (● best-F1 threshold, ■ conf {conf})",
        x=0.01,
        ha="left",
        fontsize=12,
        color="#1f1f1e",
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)


def main():
    """Parses arguments, finds the results, prints the table and saves the plot."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", help="e.g. baseline_v0 or v1")
    ap.add_argument("--dataset", help="e.g. widerface or mafa")
    ap.add_argument("--model", help="e.g. mobilenet025")
    args = ap.parse_args()

    entries = find_results(args.version, args.dataset, args.model)
    same_dataset = args.dataset is not None
    settings = ["easy", "medium", "hard"] if same_dataset else ["hard"]  # mixed datasets: all faces only
    fixed = [p for p in (args.version, args.dataset, args.model) if p is not None]
    print_table(entries, settings)
    out = RESULTS / "plots" / f"{'_'.join(fixed)}.png"
    plot(entries, settings, " / ".join(fixed), out)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
