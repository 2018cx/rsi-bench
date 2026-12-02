"""Draw performance and per-question matrices from the pilot's scored JSONL."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from pilot import read_lines


LABELS = {"codex": "Codex", "deepseek": "DeepSeek", "qwen": "Qwen"}
COLOURS = {"codex": "#185fa5", "deepseek": "#147d69", "qwen": "#9a520b"}
MAP = ["#e4e8ee", "#e9ad5c", "#4d9b8a", "#77859a"]


def draw(source, output):
    models = defaultdict(list)
    for row in read_lines(source):
        models[row["provider"]].append(row)
    order = [label for label in LABELS if label in models]
    if set(models) != set(order) or not order:
        raise ValueError("Expected at least one recognised model label")
    ids = [r["question_id"] for r in models[order[0]]]
    if any([r["question_id"] for r in models[provider]] != ids for provider in order):
        raise ValueError("Model rows do not share the same question order")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "svg.hashsalt": "rsi-sql-pilot",
                         "savefig.dpi": 300})
    fig, (scores, cases) = plt.subplots(1, 2, figsize=(12, 3.9),
                                       gridspec_kw={"width_ratios": (1, 1.9)})
    fig.subplots_adjust(left=.11, right=.98, bottom=.29, top=.73, wspace=.32)
    fig.text(.055, .96, "Text-to-SQL on BIRD Mini-Dev", fontsize=19, weight="bold", va="top")
    fig.text(.055, .855, f"{len(ids)} fixed questions · four databases · one scored attempt per model and question",
             fontsize=10, color="#445061", va="top")
    scores.set_title("A   Original database vs. test suite", loc="left", weight="bold", pad=12)
    cases.set_title("B   Per-question results", loc="left", weight="bold", pad=12)
    scores.set_axisbelow(True)
    scores.grid(axis="x", color="#e8ecf0")
    scores.set_yticks(range(len(order)), [LABELS[p] for p in order])
    scores.set_ylim(len(order) - .5, -.5)
    scores.set_xlim(-1, 106)
    scores.set_xticks((0, 25, 50, 75, 100))
    scores.set_xlabel("Questions passed (%)")
    scores.spines["left"].set_visible(False)
    scores.tick_params(axis="y", length=0)
    matrix = []
    for y, provider in enumerate(order):
        rows = models[provider]
        original = sum(r["original_strict"] for r in rows)
        suite = sum(r["suite_pass"] for r in rows)
        included = [r["nonnull_suite_pass"] for r in rows if r["nonnull_suite_pass"] is not None]
        nonnull = sum(included)
        x3 = 100 * nonnull / len(included) if included else None
        x1, x2 = 100 * original / len(rows), 100 * suite / len(rows)
        color = COLOURS[provider]
        scores.plot([x1, x2], [y, y], color=color, linewidth=2)
        scores.scatter(x1, y, s=70, facecolors="white", edgecolors=color,
                       linewidths=1.6, zorder=3)
        scores.scatter(x2, y + .13, s=30, color=color, marker="v", zorder=4)
        if x3 is not None:
            scores.scatter(x3, y - .13, s=25, color=color, marker="s", zorder=4)
        counts = f"{original} / {suite} / {nonnull}" if included else f"{original} / {suite} / —"
        scores.annotate(counts, (max(x1, x2, x3 or 0), y),
                        xytext=(8, 0), textcoords="offset points", va="center", color=color)
        matrix.append([3 if r["model_error"] else 2 if r["suite_pass"]
                       else 1 if r["original_strict"] else 0 for r in rows])
    cases.pcolormesh([i - .5 for i in range(len(ids) + 1)],
                     [i - .5 for i in range(len(order) + 1)], matrix, shading="flat",
                     cmap=ListedColormap(MAP), vmin=-.5, vmax=3.5)
    cases.invert_yaxis()
    cases.set_yticks(range(len(order)), [LABELS[p] for p in order])
    cases.set_xticks(range(len(ids)), [str(i) for i in ids], fontsize=8)
    cases.set_xlabel("Frozen BIRD question ID")
    cases.set_xticks([i - .5 for i in range(1, len(ids))], minor=True)
    cases.set_yticks([i - .5 for i in range(1, len(order))], minor=True)
    cases.grid(which="minor", color="white", linewidth=2)
    cases.tick_params(which="both", length=0)
    cases.spines[["left", "bottom"]].set_visible(False)
    for y, row in enumerate(models[p] for p in order):
        for x, item in enumerate(row):
            if not item["model_error"] and item["original_strict"]:
                mark = "*" if not item["suite_pass"] and item["nonnull_suite_pass"] else ""
                cases.text(x, y, f"{sum(item['variant_passes'])}/3{mark}",
                           ha="center", va="center", fontsize=8, color="#142b2b")
    fig.legend([Patch(facecolor=c) for c in MAP],
               ["Original failed", "Failed some variants", "All four passed", "Model error"],
               loc="lower right", bbox_to_anchor=(.985, .05), ncol=4,
               frameon=False, fontsize=8)
    fig.legend([Line2D([], [], marker=m, color="#445061", linestyle="None",
                       markerfacecolor="white" if m == "o" else "#445061")
                for m in ("o", "v", "s")],
               ["Original", "All variants", "Filtered suite"],
               loc="lower left", bbox_to_anchor=(.045, .04), ncol=3, frameon=False, fontsize=8)
    fig.text(.51, .14, "* The filtered suite omits variants with empty or all-NULL reference results.",
             fontsize=8, color="#445061")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), facecolor="white")
    svg = output.with_suffix(".svg")
    fig.savefig(svg, facecolor="white", metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_bytes(("\n".join(line.rstrip() for line in lines) + "\n").encode("utf-8"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path, help="Output basename for PNG and SVG")
    args = parser.parse_args()
    draw(args.scores, args.output)
