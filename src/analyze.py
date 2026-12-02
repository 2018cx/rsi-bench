"""Build publication figures and tables from RSI-Bench run artifacts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import mean
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import patheffects
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import ScaledTranslation
import numpy as np

from .metrics import summarize_scores
from .schema import TRACKS, write_json, write_text


ARMS = {"rsi": "RSI", "static": "Static"}
FRONTIER_GENERATION = 3
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#008C70"
PURPLE = "#98558A"
INK = "#172738"
GRID = "#DCE4EC"
ARM_COLORS = {"rsi": BLUE, "static": ORANGE}
MODEL_COLORS = (BLUE, ORANGE, GREEN, PURPLE, "#906700", "#465A73")
MARKERS = ("o", "s", "^", "D", "v", "P")

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "figure.constrained_layout.w_pad": 0.12,
    "figure.constrained_layout.h_pad": 0.11,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": GRID,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "svg.fonttype": "none",
}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _optional_json(path: Path) -> dict:
    return _read_json(path) if path.is_file() else {}


def _files(directory: Path, template: str) -> dict[int, Path]:
    pattern = re.compile(re.escape(template).replace(r"\*", r"(\d+)"))
    found = {}
    for path in directory.glob(template):
        match = pattern.fullmatch(path.name)
        if match and path.is_file():
            found[int(match[1])] = path
    return dict(sorted(found.items()))


def _accuracy(rows, models: list[str]) -> dict:
    counts = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        for scope in ("overall", row["track"]):
            passed_total_errors = counts[scope, row["model"]]
            if row.get("error"):
                passed_total_errors[2] += 1
            else:
                passed_total_errors[0] += row["passed"]
                passed_total_errors[1] += 1

    def sample(scope: str, model: str) -> dict:
        passed, evaluated, errors = counts[scope, model]
        return dict(passed=passed, evaluated=evaluated, errors=errors,
                    rate=passed / evaluated if evaluated else None)

    return {scope: {model: sample(scope, model) for model in models}
            for scope in ("overall", *TRACKS)}


def _yield(records: list[dict]) -> dict:
    gate_passes = sum(record["gate_passed"] for record in records)
    return dict(candidates=len(records), gate_passes=gate_passes,
                gate_pass_rate=gate_passes / len(records) if records else None)


def _generation(tasks: list[dict], models: list[str], candidates: list[dict]) -> dict:
    rows = [item | {"track": entry["task"]["track"]} for entry in tasks
            for item in entry["evaluation"]["model_evals"]]

    def selected_metrics(entries: list[dict]) -> dict:
        return {
            "tasks": len(entries),
            "fallbacks": sum(entry["fallback"] for entry in entries),
            **summarize_scores([entry["metrics"] for entry in entries if entry["metrics"]]),
        }

    return {
        **selected_metrics(tasks),
        **_yield(candidates),
        "accuracy": _accuracy(rows, models),
        "by_track": {
            track: {
                **selected_metrics([entry for entry in tasks if entry["task"]["track"] == track]),
                **_yield([record for record in candidates if record["track"] == track]),
            } for track in TRACKS
        },
    }


def _operator_history(playbooks: dict, candidates_by_version: dict) -> list[dict]:
    history = []
    for track in TRACKS:
        weights = {
            version: {operator["name"]: operator["weight"]
                      for operator in data["tracks"][track]["operators"]}
            for version, data in playbooks.items()
        }
        names = dict.fromkeys(name for operators in weights.values() for name in operators)
        for name in names:
            versions = {}
            previous = None
            for version, operators in weights.items():
                weight = operators.get(name)
                if weight is None:
                    change = "removed" if previous is not None else "absent"
                elif previous is None:
                    change = "baseline" if version == 0 else "added"
                elif weight < previous:
                    change = "downweighted"
                elif weight > previous:
                    change = "upweighted"
                else:
                    change = "unchanged"
                records = candidates_by_version.get((version, track, name), [])
                fitness = [record["metrics"]["fitness"] for record in records if record["metrics"]]
                versions[version] = dict(weight=weight, change=change, **_yield(records),
                                         scored=len(fitness),
                                         mean_fitness=mean(fitness) if fitness else None)
                previous = weight
            history.append(dict(track=track, operator=name, versions=versions))
    return history


def _rationale(path: Path | None, changelog: str) -> str:
    if path is not None:
        diff = path.read_text(encoding="utf-8")
        match = re.search(r"^## Rationale\s*\n(.*?)(?=^## |\Z)", diff, re.MULTILINE | re.DOTALL)
        if match and match[1].strip():
            return match[1].strip()
    return changelog


def summarize_run(run_dir: Path, frontier_path: Path | None = None) -> dict:
    baseline = _read_json(run_dir / "g0_eval.json")
    ladder = baseline["ladder"]
    models = ladder["weak"] + ladder["strong"]
    runner_summary = _optional_json(run_dir / "summary.json")
    arms = {}
    candidates_by_version = defaultdict(list)
    cases = []
    for arm in ARMS:
        generations = {}
        candidate_files = _files(run_dir, f"{arm}_g*_candidates.json")
        for generation, selected_path in _files(run_dir, f"{arm}_g*_selected.json").items():
            selected = _read_json(selected_path)
            tasks = selected["tasks"]
            candidates = []
            if generation in candidate_files:
                checkpoint = _read_json(candidate_files[generation])
                candidates = checkpoint["candidates"]
                if arm == "rsi":
                    version = checkpoint["playbook_version"]
                    for record in candidates:
                        candidates_by_version[version, record["track"], record["operator"]].append(record)
            generations[generation] = _generation(tasks, models, candidates)
            for entry in tasks:
                task, metrics = entry["task"], entry["metrics"]
                if not entry["fallback"] and task["generation"] == generation and metrics:
                    cases.append({key: task[key] for key in
                                  ("task_id", "parent_id", "track", "operator_used")}
                                 | dict(arm=arm, generation=generation, fitness=metrics["fitness"]))
        if generations or arm in runner_summary.get("arms", {}):
            arms[arm] = generations

    playbook_dir = run_dir / "playbooks"
    playbooks = {version: _read_json(path) for version, path in
                 _files(playbook_dir, "playbook_g*.json").items()}
    diffs = _files(playbook_dir, "meta_diff_g*.md")
    frontier = None
    if frontier_path is None and (run_dir / "frontier_eval.json").is_file():
        frontier_path = run_dir / "frontier_eval.json"
    if frontier_path is not None:
        payload = _read_json(frontier_path)
        frontier = dict(models=payload["models"], accuracy={
            0: _accuracy(payload["g0"], payload["models"]),
            FRONTIER_GENERATION: _accuracy(payload["rsi_g3"], payload["models"]),
        })

    cases.sort(key=lambda case: (-case["fitness"], case["task_id"]))
    return {
        "ladder": ladder,
        "g0": _generation(baseline["tasks"], models, []),
        "arms": arms,
        "runner_summary_present": bool(runner_summary),
        "frontier": frontier,
        "playbooks": {version: dict(parent_version=data["parent_version"],
                                    rationale=_rationale(diffs.get(version), data["changelog"]))
                      for version, data in playbooks.items()},
        "operators": _operator_history(playbooks, candidates_by_version),
        "usage": _optional_json(run_dir / "usage.json"),
        "top_evolved_cases": cases[:5],
    }


def _ticks(ax, generations) -> None:
    ax.set_xticks(generations, [f"G{generation}" for generation in generations])
    if generations:
        ax.set_xlim(min(generations) - 0.18, max(generations) + 0.18)


def _line_axes(ax) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="y")
    ax.tick_params(pad=7)


def _rate_axes(ax) -> None:
    ax.set_ylim(0, 1.06)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1))


def _ladder_models(data: dict) -> list[str]:
    return data["ladder"]["weak"] + data["ladder"]["strong"]


def _resurrection_curve(data: dict):
    fig, ax = plt.subplots(figsize=(9.2, 5.15), layout="constrained")
    ax.set_title("The Saturation-to-Separation Curve", loc="left", fontsize=19, pad=15)
    rsi = {0: data["g0"], **data["arms"].get("rsi", {})}
    generations = sorted(rsi)
    for i, model in enumerate(_ladder_models(data)):
        weak = model in data["ladder"]["weak"]
        ax.plot(generations, [rsi[gen]["accuracy"]["overall"][model]["rate"] for gen in generations],
                label=model, color=MODEL_COLORS[i % len(MODEL_COLORS)], marker=MARKERS[i % len(MARKERS)],
                ls="--" if weak else "-", lw=1.8 if weak else 2.8, alpha=0.75 if weak else 1,
                markersize=6.2, clip_on=False)

    frontier = data["frontier"]
    if frontier and frontier["models"]:
        endpoints = [0, FRONTIER_GENERATION]
        generations = sorted(set(generations) | set(range(FRONTIER_GENERATION + 1)))
        for i, model in enumerate(frontier["models"]):
            color = MODEL_COLORS[(i + 4) % len(MODEL_COLORS)]
            values = [frontier["accuracy"][gen]["overall"][model]["rate"] for gen in endpoints]
            offset = ScaledTranslation((i + 1) * 0.11, 0, fig.dpi_scale_trans)
            ax.plot(endpoints, values, label=f"{model} (held out)", linestyle="none",
                    marker=("X", "P", "v")[i % 3], markerfacecolor="white", markeredgecolor=color,
                    markeredgewidth=1.5, markersize=8, clip_on=False, color=color, zorder=5,
                    transform=ax.transData + offset)
    _ticks(ax, generations)
    _line_axes(ax)
    _rate_axes(ax)
    ax.set(xlabel="RSI generation", ylabel="Task accuracy")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=min(3, len(labels)),
               handlelength=2.7, fontsize=9.5)
    return fig


def _ablation(data: dict):
    fig = plt.figure(figsize=(12.4, 5.25), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.14))
    fig.suptitle("RSI vs. Static-Prompt Ablation", fontsize=19, fontweight="bold")
    arm_generations = data["arms"]
    observed = sorted({gen for generations in arm_generations.values() for gen in generations})
    panels = (
        ("A  Selected task quality", "Score", 0,
         (("mean_fitness", "Mean fitness"), ("mean_discrimination_slope", "Discrimination slope"))),
        ("B  Saturation and gate yield", "Share of tasks or candidates", 1,
         (("saturation_rate", "Saturation"), ("gate_pass_rate", "Gate pass rate"))),
    )
    for column, (title, ylabel, first, metrics) in enumerate(panels):
        ax = fig.add_subplot(grid[0, column])
        legend_ax = fig.add_subplot(grid[1, column])
        legend_ax.set_axis_off()
        ax.set_title(title, loc="left", pad=10, fontsize=13)
        ax.set(xlabel="Generation", ylabel=ylabel)
        _ticks(ax, observed if first else [0, *observed])
        _line_axes(ax)
        values = []
        for arm, label in ARMS.items():
            if arm not in arm_generations and arm_generations:
                continue
            points = arm_generations.get(arm, {})
            if first == 0:
                points = {0: data["g0"], **points}
            dashed = (0 if arm == "rsi" else 3, (4, 2))
            for (key, metric), style, marker in zip(metrics, ("-", dashed), ("o", "s")):
                series = [point[key] for point in points.values()]
                values.extend(value for value in series if value is not None)
                ax.plot(list(points), series, color=ARM_COLORS[arm], lw=2.1, linestyle=style,
                        marker=marker, markersize=5, label=f"{label} · {metric}")
        if first:
            _rate_axes(ax)
        else:
            ax.set_ylim(min(0, min(values, default=0) - 0.07), 1.04)
            ax.axhline(0, color=GRID, lw=1)
        if values:
            legend_ax.legend(*ax.get_legend_handles_labels(), loc="center", ncols=2,
                             fontsize=8.8, columnspacing=1.1)
        else:
            ax.text(0.5, 0.53, "Awaiting completed generation data", transform=ax.transAxes,
                    ha="center", color="#465A73")
    return fig


def _percent(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.0%}" if abs(100 * value - round(100 * value)) < 1e-7 else f"{value:.1%}"


def _number(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _heatmap(ax, values, columns, rows, *, fmt, scale=1, palette="cividis"):
    matrix = np.array(values, dtype=float)
    cmap = plt.colormaps[palette].with_extremes(bad="#F0F3F7")
    chart = ax.pcolormesh(np.arange(len(columns) + 1) - 0.5, np.arange(len(rows) + 1) - 0.5,
                          matrix, cmap=cmap, vmin=0, vmax=scale, edgecolors="white", linewidth=0.8)
    ax.set(xlim=(-0.5, len(columns) - 0.5), ylim=(len(rows) - 0.5, -0.5))
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(axis="both", pad=7)
    ax.spines["bottom"].set_visible(False)
    for row, line in enumerate(values):
        for column, value in enumerate(line):
            if value is None:
                color = "#526374"
            else:
                rgb = cmap(value / scale)[:3]
                brightness = sum(component * weight for component, weight in zip(rgb, (0.21, 0.72, 0.07)))
                color = "white" if brightness < 0.48 else INK
            ax.text(column, row, fmt(value), ha="center", va="center", color=color, fontsize=10)
    return chart


def _track_heatmap(data: dict):
    models = _ladder_models(data)
    frontier = data["frontier"]
    held_out = frontier["models"] if frontier else []
    height = max(4.9, 1.4 + 0.35 * (len(models) + len(held_out)))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, height), layout="constrained")
    fig.suptitle("Task Accuracy Across Four Tracks", fontsize=19, fontweight="bold")
    rsi = data["arms"].get("rsi", {})
    latest = max(rsi, default=FRONTIER_GENERATION)
    panels = ((0, "G0 baseline", data["g0"]), (latest, f"RSI G{latest}", rsi.get(latest)))
    for ax, (generation, title, panel) in zip(axes, panels):
        ladder = panel["accuracy"] if panel else {}
        held_out_accuracy = frontier["accuracy"].get(generation, {}) if frontier else {}
        values = [[ladder.get(track, {}).get(model, {}).get("rate") for track in TRACKS]
                  for model in models]
        values += [[held_out_accuracy.get(track, {}).get(model, {}).get("rate") for track in TRACKS]
                   for model in held_out]
        chart = _heatmap(ax, values, TRACKS, models + held_out, fmt=_percent)
        ax.set_title(title, fontsize=13, pad=9)
        if held_out:
            ax.axhline(len(models) - 0.5, color="white", lw=4)
    axes[1].tick_params(labelleft=False)
    colorbar = fig.colorbar(chart, ax=axes, location="right", shrink=0.86, pad=0.025,
                           ticks=[0, 0.25, 0.5, 0.75, 1], format=PercentFormatter(1))
    colorbar.outline.set_visible(False)
    colorbar.solids.set_rasterized(False)
    return fig


def _operator_evolution(data: dict):
    operators = data["operators"]
    versions = list(data["playbooks"])
    names = [fill(f"{operator['track']} · {operator['operator']}", width=48, break_on_hyphens=False)
             for operator in operators]
    wrap_lines = max((label.count("\n") for label in names), default=0)
    height = max(4.6, (0.34 + 0.13 * wrap_lines) * len(operators) + 2.2)
    fig, axes = plt.subplots(1, 3, figsize=(12.8, height), layout="constrained")
    fig.suptitle("Meta-RSI Operator Dynamics", fontsize=19, fontweight="bold")
    if not operators:
        for ax in axes:
            ax.set_axis_off()
        axes[1].text(0.5, 0.5, "Awaiting playbook snapshots", ha="center", va="center",
                     transform=axes[1].transAxes)
        return fig

    max_weight = max(point["weight"] or 0 for operator in operators
                     for point in operator["versions"].values())
    columns = [f"G{version}" for version in versions]
    for ax, key, title, fmt, scale in zip(
        axes,
        ("weight", "gate_pass_rate", "mean_fitness"),
        ("Playbook weight", "Candidate gate pass rate", "Mean candidate fitness"),
        (_number, _percent, _number),
        (max_weight, 1, 1),
    ):
        values = [[operator["versions"][version][key] for version in versions]
                  for operator in operators]
        _heatmap(ax, values, columns, names, fmt=fmt, scale=scale,
                 palette="Blues" if key == "weight" else "cividis")
        ax.set_title(title, fontsize=12, pad=9)
        ax.tick_params(labelsize=8.8, labelleft=key == "weight")
        for row, operator in enumerate(operators):
            if row and operator["track"] != operators[row - 1]["track"]:
                ax.axhline(row - 0.5, color="white", linewidth=3)
            if key == "weight":
                for column, version in enumerate(versions):
                    change = operator["versions"][version]["change"]
                    if change in ("added", "downweighted"):
                        color, dash = (GREEN, "-") if change == "added" else (ORANGE, ":")
                        ax.add_patch(Rectangle((column - 0.47, row - 0.45), 0.94, 0.90,
                                               fill=False, edgecolor=color, ls=dash, lw=2,
                                               path_effects=[patheffects.withStroke(
                                                   linewidth=3.3, foreground="white")]))
    axes[1].set_xlabel("Playbook version", labelpad=7)
    fig.legend(handles=[
        Line2D([], [], lw=2, color=GREEN, label="New or reintroduced operator"),
        Line2D([], [], lw=2, color=ORANGE, ls=":", label="Downweighted operator"),
    ], loc="outside lower center", ncols=2, fontsize=9.5)
    return fig


def _markdown_table(headers, rows) -> str:
    def cell(value) -> str:
        return str(value).replace("|", r"\|").replace("\n", " ")

    def line(values) -> str:
        return "| " + " | ".join(map(cell, values)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def _sample(sample: dict) -> str:
    if not sample or sample["rate"] is None:
        return "—"
    return f"{_percent(sample['rate'])} ({sample['passed']}/{sample['evaluated']})"


def report_tables(data: dict) -> str:
    sections = ["# RSI-Bench results"]
    models = _ladder_models(data)
    rsi = data["arms"].get("rsi", {})
    checkpoints = [("Shared", 0, data["g0"])] + [
        (ARMS[arm], generation, metrics)
        for arm, generations in data["arms"].items() for generation, metrics in generations.items()
    ]

    def section(title: str, headers, rows, note: str = "") -> None:
        content = _markdown_table(headers, rows)
        sections.extend((f"## {title}", content))
        if note:
            sections.append(note)

    section("Ladder accuracy by generation", ["Arm", "Generation", *models], [
        [arm, f"G{generation}", *(_sample(metrics["accuracy"]["overall"][model]) for model in models)]
        for arm, generation, metrics in checkpoints
    ], "Each cell shows the pass rate and passed/evaluated counts. API errors are excluded "
       "from the denominator. Missing observations appear as —.")

    section("RSI vs. Static", [
        "Arm", "Generation", "Selected", "Fallbacks", "Mean fitness", "Discrimination slope",
        "Saturation", "Gate yield", "Gate passes / candidates",
    ], [
        [arm, f"G{generation}", metrics["tasks"], metrics["fallbacks"],
         _number(metrics["mean_fitness"], 3), _number(metrics["mean_discrimination_slope"], 3),
         _percent(metrics["saturation_rate"]), _percent(metrics["gate_pass_rate"]),
         f"{metrics['gate_passes']}/{metrics['candidates']}" if metrics["candidates"] else "—"]
        for arm, generation, metrics in checkpoints
    ], "Saturation and mean scores use selected tasks with complete ladder scores. Gate yield "
       "uses all candidate slots, including slots that fail after repair attempts.")

    frontier = data["frontier"]
    latest = max(rsi, default=FRONTIER_GENERATION)
    latest_accuracy = rsi.get(latest, {}).get("accuracy", {})
    track_rows = [
        [track, model, _sample(data["g0"]["accuracy"][track][model]),
         _sample(latest_accuracy.get(track, {}).get(model, {}))]
        for track in TRACKS for model in models
    ]
    if frontier:
        for track in TRACKS:
            for model in frontier["models"]:
                track_rows.append([
                    track, model, _sample(frontier["accuracy"][0][track][model]),
                    _sample(frontier["accuracy"].get(latest, {}).get(track, {}).get(model, {})),
                ])
    section("Per-track accuracy", ["Track", "Model", "G0", f"RSI G{latest}"], track_rows)

    if frontier:
        frontier_rows = []
        for model in frontier["models"]:
            g0 = frontier["accuracy"][0]["overall"][model]
            g3 = frontier["accuracy"][FRONTIER_GENERATION]["overall"][model]
            delta = g3["rate"] - g0["rate"] if g0["rate"] is not None and g3["rate"] is not None else None
            frontier_rows.append([model, _sample(g0), _sample(g3),
                                  f"{100 * delta:+.1f} pp" if delta is not None else "—"])
        section("Held-out frontier transfer", ["Model", "G0", "RSI G3", "Change"], frontier_rows)

    usage = data["usage"]
    if usage:
        usage_rows = []
        for model, stats in [*sorted(usage["by_model"].items()), ("**Total**", usage["total"])]:
            requests = stats["requests"]
            seconds = stats["latency_seconds"]
            usage_rows.append([
                model, f"{requests:,}", f"{stats['responses']:,}", f"{stats['prompt_tokens']:,}",
                f"{stats['completion_tokens']:,}", f"{stats['reasoning_tokens']:,}",
                f"{stats['total_tokens']:,}", _number(seconds, 1),
                _number(seconds / requests if requests else None, 2),
            ])
        section("Token and latency cost", [
            "Model", "Requests", "Responses", "Prompt tokens", "Completion tokens",
            "Reasoning tokens", "Total tokens", "Request seconds", "Seconds / request",
        ], usage_rows, "Request seconds sum per-request latency across workers. Reasoning tokens "
                        "are reported within completion tokens when supplied by the API.")
    else:
        sections.extend(("## Token and latency cost", "Awaiting usage data."))

    section("Top evolved case studies", ["Task ID", "Parent ID", "Arm", "Track", "Operator", "Fitness"], [
        [case["task_id"], case["parent_id"], ARMS[case["arm"]], case["track"],
         case["operator_used"], _number(case["fitness"], 3)]
        for case in data["top_evolved_cases"]
    ], "Ranked by fitness among newly selected evolved tasks.")

    if data["playbooks"]:
        section("Playbook updates", ["Playbook", "Rationale"], [
            [f"G{version}", metadata["rationale"]] for version, metadata in data["playbooks"].items()
        ])
        section("RSI operator performance", [
            "Track", "Operator", "Playbook", "Weight", "Change",
            "Gate passes / candidates", "Gate yield", "Scored", "Mean fitness",
        ], [
            [operator["track"], operator["operator"], f"G{version}", _number(point["weight"]),
             point["change"], f"{point['gate_passes']}/{point['candidates']}" if point["candidates"] else "—",
             _percent(point["gate_pass_rate"]), point["scored"], _number(point["mean_fitness"], 3)]
            for operator in data["operators"] for version, point in operator["versions"].items()
            if point["weight"] is not None or point["change"] == "removed"
        ], "Candidate outcomes are associated with the playbook version recorded by the runner.")
    return "\n\n".join(sections) + "\n"


def generate_report(run_dir: Path, out_dir: Path, frontier_path: Path | None = None) -> dict:
    data = summarize_run(run_dir, frontier_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "fig1_resurrection_curve": _resurrection_curve,
        "fig2_rsi_vs_static": _ablation,
        "fig3_track_heatmap": _track_heatmap,
        "fig4_operator_evolution": _operator_evolution,
    }
    with plt.rc_context(STYLE):
        for name, plot in figures.items():
            figure = plot(data)
            try:
                figure.savefig(out_dir / f"{name}.png", dpi=200, facecolor="white")
                figure.savefig(out_dir / f"{name}.svg", facecolor="white")
            finally:
                plt.close(figure)
    write_json(out_dir / "metrics_summary.json", data)
    write_text(out_dir / "tables.md", report_tables(data))
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--frontier", type=Path, help="Defaults to frontier_eval.json in the run directory if present.")
    args = parser.parse_args(argv)
    try:
        generate_report(args.run_dir, args.out_dir, args.frontier)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Could not build report: {exc}\n")
    print(f"Saved figures and tables to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
