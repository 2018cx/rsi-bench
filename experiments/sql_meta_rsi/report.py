"""Build the audited data and publication figures for the SQL Meta-RSI run."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from experiments.sql_meta_rsi import run, tasks


ROLES = (*run.LADDER, "codex")
LABELS = {"qwen": "Qwen", "deepseek": "DeepSeek", "codex": "Codex (held out)"}


def gsummary(rows, entry):
    n = len(rows)
    passes = {role: sum(row["outcomes"][role] == "pass" for row in rows) for role in ROLES}
    return {
        "n": n, "passes": passes,
        "ladder_gap": (passes["deepseek"] - passes["qwen"]) / n,
        "ladder_saturation": mean(all(row["outcomes"][r] == "pass" for r in run.LADDER)
                                  for row in rows),
        "all_fail": mean(all(row["outcomes"][r] != "pass" for r in run.LADDER) for row in rows),
        "mean_fitness": mean(row["fitness"] for row in rows),
        "gate_pass": sum(slot["gate_pass"] for slot in entry["telemetry"].values()) if entry else None,
        "gate_slots": len(entry["candidates"]) if entry else None,
        "selected_children": sum(row["changed"] for row in rows),
        "playbook": entry["playbook"] if entry else None,
        "operators": entry["telemetry"] if entry else None,
        "tasks": rows,
    }


def compare(history):
    a = {row["qid"]: row for row in history["adaptive"][-1]["tasks"]}
    f = {row["qid"]: row for row in history["frozen"][-1]["tasks"]}
    contrasts = {}
    for role in ROLES:
        effects = {qid: int(a[qid]["outcomes"][role] == "pass") -
                   int(f[qid]["outcomes"][role] == "pass") for qid in a}
        clusters = defaultdict(list)
        for qid, effect in effects.items():
            clusters[a[qid]["db"]].append(effect)
        # Exact resampling distribution with replacement over the four database groups.
        # Preserve the within-database task pairing and dependence.
        ordered = sorted(mean(e for block in sample for e in block)
                         for sample in product(clusters.values(), repeat=len(clusters)))
        contrasts[role] = {
            "adaptive_only": sum(v == 1 for v in effects.values()),
            "frozen_only": sum(v == -1 for v in effects.values()),
            "delta": mean(effects.values()),
            "cluster_percentile_interval": [ordered[round((len(ordered) - 1) * p)]
                                            for p in (0.025, 0.975)],
        }
    return contrasts


def collect(root, verify):
    if not (root / "complete.json").is_file():
        raise ValueError("complete all generations before reporting")
    g0 = run.get(root / "g0.json")
    qids = {row["qid"] for row in g0}
    histories = {}
    rewrite_log = {}
    for arm in run.ARMS:
        history = []
        prior = g0
        rewrite_log[arm] = {}
        for g in range(run.GENERATIONS + 1):
            entry = run.get(root / f"{arm}-g{g}.json") if g else None
            if entry:
                if len(entry["candidates"]) != len(qids) * run.SLOTS:
                    raise ValueError(f"{arm} G{g}: inconsistent candidate budget")
                book = run.P0 if arm == "frozen" or g == 1 else rewrite_log[arm][g - 1]["proposal"]
                if entry["playbook"] != book:
                    raise ValueError(f"{arm} G{g}: incorrect playbook")
                if g < run.GENERATIONS:
                    rewrite = run.get(root / f"{arm}-g{g}-rewrite.json")
                    rewrite_log[arm][g] = {k: rewrite[k] for k in ("proposal", "rationale", "applied")}
                selected = entry["selected"]
                recomputed = run.select(root, prior, entry["candidates"])
                if [t["id"] for t in recomputed] != [t["id"] for t in selected]:
                    raise ValueError(f"{arm} G{g}: irreproducible selection")
                if run.telemetry(entry["candidates"], selected) != entry["telemetry"]:
                    raise ValueError(f"{arm} G{g}: irreproducible telemetry")
            else:
                selected = g0
            if {task["qid"] for task in selected} != qids or len(selected) != len(qids):
                raise ValueError(f"{arm} G{g}: missing or duplicate seed lineage")
            rows = []
            prior_by_qid = {task["qid"]: task["id"] for task in prior}
            for task in selected:
                outcomes = run.results(root, task, ROLES)
                metrics = run.score_task(outcomes["qwen"] == "pass", outcomes["deepseek"] == "pass",
                                         1.0, 0.0)
                rows.append({
                    "qid": task["qid"], "id": task["id"], "parent_id": task["parent_id"],
                    "db": task["db"], "operator": task["operator"], "change": task["change"],
                    "changed": task["id"] != prior_by_qid[task["qid"]],
                    "fitness": metrics.fitness, "outcomes": outcomes,
                })
            history.append(gsummary(rows, entry))
            prior = selected
        histories[arm] = history
    for generation in (0, 1):
        if histories["adaptive"][generation] != histories["frozen"][generation]:
            raise ValueError("the common G0/G1 controls diverged")
    known = run.showcases(root)
    candidates = {}
    for arm in run.ARMS:
        for g in range(1, run.GENERATIONS + 1):
            entry = run.get(root / f"{arm}-g{g}.json")
            candidates.update((row["task"]["id"], row["task"])
                              for row in entry["candidates"] if row["task"])
    accounted = {}
    for role in ROLES:
        files = list((root / "responses" / role).glob("*.json"))
        scope = known if role == "codex" else {**known, **candidates}
        if {p.stem for p in files} != set(scope):
            raise ValueError(f"{role}: response files differ from the complete expected scope")
        receipts = [run.get(p) for p in files]
        variants = Counter(r["served_model"] for r in receipts)
        accounted[role] = {
            "responses": len(receipts), "served_models": dict(variants),
            "transport_attempts": sum(r["transport_attempts"] for r in receipts),
            "finish_reasons": dict(Counter(r["finish"] for r in receipts)),
        }
        if role == "codex":
            accounted[role]["cli_versions"] = sorted({r["cli_version"] for r in receipts})
        if verify:
            for receipt in receipts:
                outcome = run.score(scope[receipt["id"]], receipt["response"])
                if outcome != receipt["status"]:
                    raise ValueError(f"{role} {receipt['id']}: score replay mismatch")
    return {
        "manifest": run.get(root / "manifest.json"), "history": histories,
        "g3_comparison": compare(histories), "playbook_rewrites": rewrite_log,
        "model_receipts": accounted, "execution_replayed": verify,
    }


def figures(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    colors = {"qwen": "#705598", "deepseek": "#007D83", "codex": "#C24F22"}
    arm_colors = {"adaptive": "#157681", "frozen": "#616873"}
    style = {"adaptive": "-", "frozen": "--"}
    series = data["history"]
    stages = range(4)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": "#263747", "text.color": "#263747",
        "axes.edgecolor": "#a3abb3", "xtick.color": "#263747", "ytick.color": "#263747",
        "axes.titleweight": "bold", "axes.titlesize": 12.2, "svg.fonttype": "none",
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 3, figsize=(14.3, 7.7))
    fig.subplots_adjust(left=.072, right=.983, top=.864, bottom=.125, wspace=.37, hspace=.53)
    fig.text(.072, .952, "SQL Meta-RSI", fontsize=19, weight="bold")
    calibrated = all(row["qid"] > 100000 for row in series["adaptive"][0]["tasks"])
    cohort = "single-table seeds on BIRD databases" if calibrated else "BIRD questions"
    count = series["adaptive"][0]["n"]
    fig.text(.072, .913, f"Three generations on {count} {cohort} · paired adaptive and frozen playbooks",
             fontsize=10.7, color="#4f5f70")

    def panel(ax, letters, title):
        ax.set_title(f"{letters}  {title}", loc="left", pad=11)

    def trend(ax, percent=True, x=stages):
        ax.set_xticks(list(x), [f"G{n}" for n in x])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e6ecef", linewidth=.9)
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=3.5)

    for index, arm in enumerate(run.ARMS):
        ax = axes[0, index]
        panel(ax, "AB"[index], f"{arm.title()} playbook")
        trend(ax)
        ax.set_ylim(-.025, 1.025)
        ax.yaxis.set_major_locator(MultipleLocator(.25))
        ax.axvspan(-.13, 1.12, color="#f1f4f7", zorder=0)
        for role, marker in zip(ROLES, ("o", "s", "^"), strict=True):
            values = [entry["passes"][role] / entry["n"] for entry in series[arm]]
            ax.plot(stages, values, style[arm], color=colors[role], marker=marker,
                    markerfacecolor="none" if role == "deepseek" else colors[role],
                    markeredgewidth=1.4, linewidth=2, ms=7 if role == "deepseek" else 5.7,
                    label=LABELS[role], clip_on=False)
        ax.set_ylabel("Accuracy")
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(.0, -.30), ncol=3, frameon=False,
                      fontsize=8.1, columnspacing=.9, handlelength=1.5, handletextpad=.4)

    ax = axes[0, 2]
    panel(ax, "C", "Ladder separation")
    trend(ax)
    ax.axhline(0, color="#8793a0", lw=.9, zorder=1)
    ax.axvspan(-.13, 1.12, color="#f1f4f7", zorder=0)
    ax.set_ylabel("DeepSeek − Qwen (percentage points)")
    separation = [entry["ladder_gap"] for history in series.values() for entry in history]
    lower = min(-.1, min(separation) - .08)
    upper = max(.1, max(separation) + .08)
    ax.set_ylim(lower, upper)
    ax.yaxis.set_major_locator(MultipleLocator(.1))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{100*y:.0f}"))
    for arm in run.ARMS:
        ax.plot(stages, [e["ladder_gap"] for e in series[arm]], style[arm], color=arm_colors[arm],
                linewidth=2, marker="o" if arm == "adaptive" else "D",
                markerfacecolor="none" if arm == "frozen" else arm_colors[arm],
                ms=7.4 if arm == "frozen" else 5.5, label=arm.title())
    ax.legend(loc="lower left", bbox_to_anchor=(.0, -.30), ncol=2, frameon=False, fontsize=8.3)

    ax = axes[1, 0]
    panel(ax, "D", "Executable gate yield")
    trend(ax, x=(1, 2, 3))
    ax.set_ylabel("Valid candidates")
    ax.set_ylim(-.04, 1.08)
    ax.yaxis.set_major_locator(MultipleLocator(.25))
    for arm, shift in zip(run.ARMS, (-.16, .16), strict=True):
        for stage, entry in enumerate(series[arm][1:], start=1):
            accepted, proposed = entry["gate_pass"], entry["gate_slots"]
            rate = accepted / proposed
            ax.bar(stage + shift, rate, width=.28, color=arm_colors[arm],
                   alpha=1 if arm == "adaptive" else .52)
            ax.text(stage + shift, rate + .04, f"{accepted}/{proposed}", ha="center", va="bottom", fontsize=8.1)
    ax.legend(handles=[Patch(facecolor=arm_colors[arm], alpha=1 if arm == "adaptive" else .52,
                             label=arm.title()) for arm in run.ARMS],
              loc="lower left", bbox_to_anchor=(.0, -.30), ncol=2, frameon=False, fontsize=8.3)

    ax = axes[1, 1]
    panel(ax, "E", "Operator weights")
    cells = [[entry["playbook"]["weights"][op] for entry in series[arm][1:]]
             for arm in run.ARMS for op in tasks.OPERATORS]
    ax.pcolormesh(cells, cmap="GnBu", vmin=0, vmax=5, edgecolors="white", linewidths=1.5)
    ax.set_xticks([.5, 1.5, 2.5], ["G1", "G2", "G3"])
    ax.set_yticks([n + .5 for n in range(6)], ["Rename", "Distractor", "Combined"] * 2)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.axhline(3, color="#405365", lw=1.1)
    for i, row in enumerate(cells):
        for j, value in enumerate(row):
            ax.text(j + .5, i + .5, value, ha="center", va="center",
                    color="white" if value >= 4 else "#263747")
    ax.spines[:].set_visible(False)
    for text, y in (("Adaptive", 1.5), ("Frozen", 4.5)):
        ax.text(3.07, y, text, fontsize=8.3, va="center", rotation=270)

    ax = axes[1, 2]
    panel(ax, "F", "G3 paired outcomes")
    a = series["adaptive"][-1]["tasks"]
    f = series["frozen"][-1]["tasks"]
    qids = [row["qid"] for row in a]
    labels = [f"S{qid - 100000:02d}" for qid in qids] if calibrated else qids
    values = [[int(aa["outcomes"][role] == "pass") * 2 + int(ff["outcomes"][role] == "pass")
               for aa, ff in zip(a, f, strict=True)] for role in ROLES]
    pair_colors = ["#edf0f2", "#8f5b88", "#168289", "#293e54"]
    ax.pcolormesh(values, cmap=ListedColormap(pair_colors), norm=BoundaryNorm(range(5), 4),
                  edgecolors="white", linewidths=1.1)
    ax.set_yticks([.5, 1.5, 2.5], ["Qwen", "DeepSeek", "Codex"])
    ax.set_xticks([i + .5 for i in range(len(qids))], labels, rotation=55, fontsize=7.9)
    for label, aa, ff in zip(ax.get_xticklabels(), a, f, strict=True):
        if aa["id"] != ff["id"]:
            label.set_fontweight("bold")
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.legend(handles=[Patch(facecolor=color, label=label) for color, label in zip(
        pair_colors, ("Both fail", "Frozen only", "Adaptive only", "Both pass"), strict=True)],
        loc="lower left", bbox_to_anchor=(-.10, -.42), ncol=4, fontsize=7.6,
        frameon=False, columnspacing=.9, handlelength=1.0)
    fig.text(.072, .017, "Shaded G0–G1 stages share tasks and responses. G2–G3 apply the playbook treatment. "
             "A pass requires agreement on two SQLite snapshots.\n"
             "Bold IDs in F denote lineages with different G3 task variants.", fontsize=9, color="#4f5f70")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(out / f"sql_meta_rsi.{ext}", dpi=270)
    plt.close(fig)


def markdown(data, out):
    lines = [
        "# SQL Meta-RSI results", "", "## Selected suites", "",
        "| Arm | Stage | Qwen | DeepSeek | Codex (held out) | Ladder gap | Both ladder models pass | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, history in data["history"].items():
        for g, entry in enumerate(history):
            counts = [f"{entry['passes'][role]}/{entry['n']}" for role in ROLES]
            gate = f"{entry['gate_pass']}/{entry['gate_slots']}" if g else "–"
            lines.append(f"| {arm} | G{g} | " + " | ".join(counts)
                         + f" | {100 * entry['ladder_gap']:+.1f} pp | {entry['ladder_saturation']:.0%} | {gate} |")
    a = data["history"]["adaptive"][-1]["tasks"]
    f = data["history"]["frozen"][-1]["tasks"]
    same = sum(x["id"] == y["id"] for x, y in zip(a, f, strict=True))
    lines.extend((
        "", "## Paired G3 comparison", "",
        f"Each seed lineage contributes one paired observation. The arms share the exact task "
        f"variant on {same}/{len(a)} lineages. The 95% cluster-bootstrap intervals resample four "
        "databases and are descriptive. An interval of [0, 0] reflects identical observed per-lineage "
        "outcomes. Equivalence beyond this cohort requires additional data.", "",
        "| Model | Adaptive only | Frozen only | Adaptive − frozen | 95% interval |",
        "|---|---:|---:|---:|---:|",
    ))
    for role, stats in data["g3_comparison"].items():
        lo, hi = stats["cluster_percentile_interval"]
        lines.append(f"| {LABELS[role]} | {stats['adaptive_only']} | {stats['frozen_only']} | "
                     f"{100 * stats['delta']:+.1f} pp | [{100 * lo:+.1f}, {100 * hi:+.1f}] pp |")
    lines.extend(("", "## Adaptive playbook decisions", ""))
    for g, rewrite in data["playbook_rewrites"]["adaptive"].items():
        p = rewrite["proposal"]
        lines.append(f"- After G{g}, weights {p['weights']}, {p['rename_scope']} rename scope, "
                     f"up to {p['rename_columns']} columns, {p['decoy_keep']}% distractor retention, "
                     f"{p['distractor_style']} style. {rewrite['rationale']}")
    lines.extend(("", "## Inference accounting", "", "| Model | Unique responses | Transport attempts |",
                  "|---|---:|---:|"))
    for role, receipt in data["model_receipts"].items():
        lines.append(f"| {LABELS[role]} | {receipt['responses']} | {receipt['transport_attempts']} |")
    lines.append("")
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    if args.run_dir is None and args.summary is None:
        parser.error("--run-dir or --summary is required")
    args.output.mkdir(parents=True, exist_ok=True)
    data = collect(args.run_dir, args.verify) if args.run_dir else run.get(args.summary)
    run.put(args.output / "results.json", data)
    markdown(data, args.output)
    if not args.no_figures:
        figures(data, args.output)


if __name__ == "__main__":
    main()
