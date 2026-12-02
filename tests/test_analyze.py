"""Offline report tests using synthetic runner checkpoints."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analyze import summarize_run
from src.metrics import score_task
from src.schema import TRACKS, write_json


WEAK = ["qwen3.8-27b", "qwen3.5-flash"]
STRONG = ["qwen4-max", "deepseek-v4-pro"]
MODELS = WEAK + STRONG
FRONTIER = ["Codex / gpt-6.2-sol", "Gemini / gemini-4-neon"]
FIGURES = {
    "fig1_resurrection_curve": "The Saturation-to-Separation Curve",
    "fig2_rsi_vs_static": "RSI vs. Static-Prompt Ablation",
    "fig3_track_heatmap": "Task Accuracy Across Four Tracks",
    "fig4_operator_evolution": "Meta-RSI Operator Dynamics",
}


def _entries(arm: str, generation: int, pass_counts: tuple[int, ...]) -> list[dict]:
    entries = []
    for track_index, track in enumerate(TRACKS):
        for index in range(5):
            position = 5 * track_index + index
            seed_id = f"{track}_{index + 1:02}"
            task_id = f"{seed_id}_{arm}_g{generation}" if generation else f"{seed_id}_g0"
            parent_id = None
            if generation:
                parent_id = (f"{seed_id}_{arm}_g{generation - 1}" if generation > 1
                             else f"{seed_id}_g0")
            evaluations = [
                dict(model=model, tier="weak" if rank < 2 else "strong", passed=(
                    (position * 7 + rank * 3 + generation * 2) % 20 < pass_counts[rank]
                ), reason="fixture", error=(arm == "rsi" and generation == 3
                                            and position == rank == 0))
                for rank, model in enumerate(MODELS)
            ]
            metrics = None
            if not any(row["error"] for row in evaluations):
                weak, strong = (sum(row["passed"] for row in tier) / 2
                                for tier in (evaluations[:2], evaluations[2:]))
                metrics = score_task(weak, strong, 0.9, 0.35 if generation else 0).to_dict()
            entries.append(dict(
                task=dict(task_id=task_id, seed_id=seed_id, parent_id=parent_id,
                          generation=generation, track=track, operator_used="seed"),
                evaluation=dict(task_id=task_id, model_evals=evaluations),
                metrics=metrics, fallback=False,
            ))
    return entries


@pytest.fixture
def synthetic_run(tmp_path):
    run = tmp_path / "fixture_run"
    playbook_dir = run / "playbooks"
    original = json.loads((ROOT / "playbooks" / "playbook_g0.json").read_text())
    playbooks = [original]
    for version in (1, 2):
        current = deepcopy(playbooks[-1])
        current.update(version=version, parent_version=version - 1, changelog="Fallback changelog")
        code_ops = current["tracks"]["code"]["operators"]
        code_ops[0]["weight"] -= 0.25
        if version == 1:
            code_ops.append(code_ops[0] | {"name": "boundary_budget", "weight": 0.85})
        playbooks.append(current)
        rationale = ("Shift weight toward held-out boundary cases." if version == 1 else
                     "Reward candidates that reject naive answers.")
        playbook_dir.mkdir(parents=True, exist_ok=True)
        (playbook_dir / f"meta_diff_g{version}.md").write_text(
            f"# Playbook G{version}\n\n## Rationale\n\n{rationale}\n\n## code\n\nOperator edit.\n"
        )
    for version, playbook in enumerate(playbooks):
        write_json(playbook_dir / f"playbook_g{version}.json", playbook)

    ladder = {"weak": WEAK, "strong": STRONG}
    write_json(run / "g0_eval.json", dict(generation=0, ladder=ladder,
                                         tasks=_entries("seed", 0, (20, 19, 20, 20))))
    arms = dict(rsi=[(11, 14, 17, 18), (8, 10, 16, 15), (5, 7, 13, 14)],
                static=[(14, 15, 19, 20), (12, 15, 18, 19), (11, 13, 18, 19)])
    for arm, generations in arms.items():
        for generation, pass_counts in enumerate(generations, 1):
            version = generation - 1 if arm == "rsi" else 0
            tasks = _entries(arm, generation, pass_counts)
            if generation == 3 and arm == "static":
                tasks[0] = previous_tasks[0] | {"fallback": True}
            for item in tasks:
                track = item["task"]["track"]
                operators = playbooks[version]["tracks"][track]["operators"]
                operator = "boundary_budget" if track == "code" and version else operators[0]["name"]
                item["task"]["operator_used"] = operator
            write_json(run / f"{arm}_g{generation}_selected.json", dict(
                arm=arm, generation=generation, playbook_version=version, tasks=tasks,
            ))
            records = []
            for position, passed in ((0, True), (1, False), (5, False), (10, True),
                                     (11, True), (15, False)):
                item = tasks[position]
                records.append(dict(track=item["task"]["track"], operator=item["task"]["operator_used"],
                                    gate_passed=passed,
                                    metrics=item["metrics"] if passed else None))
            write_json(run / f"{arm}_g{generation}_candidates.json", dict(
                arm=arm, generation=generation, playbook_version=version, candidates=records,
            ))
            previous_tasks = tasks
    write_json(run / "summary.json", dict(ladder=ladder, arms={arm: {} for arm in arms}))
    usage = dict(requests=30, responses=29, prompt_tokens=1200, completion_tokens=600,
                 reasoning_tokens=200, total_tokens=1800, latency_seconds=90.0)
    write_json(run / "usage.json", dict(by_model={MODELS[0]: usage}, total=usage))
    return run


@pytest.fixture
def frontier_eval(tmp_path):
    def rows(generation, passes):
        return [
            dict(model=model, task_id=f"{track}_{index + 1:02}_g{generation}",
                 track=track, passed=5 * track_index + index < passes[model_index],
                 reason="fixture")
            for model_index, model in enumerate(FRONTIER)
            for track_index, track in enumerate(TRACKS)
            for index in range(5)
        ]

    path = tmp_path / "held_out.json"
    write_json(path, dict(models=FRONTIER, g0=rows(0, (20, 19)), rsi_g3=rows(3, (17, 12))))
    return path


@pytest.mark.parametrize("include_frontier", [False, True], ids=["ladder", "frontier"])
def test_cli_generates_figures_and_tables(tmp_path, synthetic_run, frontier_eval, include_frontier):
    out = tmp_path / "report"
    command = [sys.executable, "-m", "src.analyze", "--run-dir", str(synthetic_run),
               "--out-dir", str(out)]
    if include_frontier:
        command += ["--frontier", str(frontier_eval)]
    before = {path: path.read_bytes() for path in synthetic_run.rglob("*") if path.is_file()}
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    for name, title in FIGURES.items():
        with Image.open(out / f"{name}.png") as image:
            assert image.format == "PNG"
            assert image.info["dpi"] == pytest.approx((200, 200), abs=0.1)
            assert image.width >= 1700 and image.height >= 850
            image.verify()
        svg = ElementTree.parse(out / f"{name}.svg").getroot()
        assert svg.find(".//{http://www.w3.org/2000/svg}image") is None
        svg_text = " ".join(svg.itertext())
        assert title in svg_text
        if name in ("fig1_resurrection_curve", "fig3_track_heatmap"):
            assert MODELS[0] in svg_text
            assert (FRONTIER[0] in svg_text) == include_frontier
        if name == "fig4_operator_evolution":
            assert "boundary_budget" in svg_text
            assert "New or reintroduced operator" in svg_text and "Downweighted operator" in svg_text

    tables = (out / "tables.md").read_text()
    for heading in ("Ladder accuracy by generation", "RSI vs. Static", "Per-track accuracy",
                    "Token and latency cost", "Top evolved case studies", "RSI operator performance"):
        assert f"## {heading}" in tables
    assert "Shift weight toward held-out boundary cases." in tables
    assert "1,800" in tables and "3.00" in tables
    assert ("## Held-out frontier transfer" in tables) == include_frontier
    if include_frontier:
        assert "85% (17/20)" in tables and "-35.0 pp" in tables

    metrics = json.loads((out / "metrics_summary.json").read_text())
    assert metrics["runner_summary_present"]
    assert (metrics["frontier"] is not None) == include_frontier
    assert metrics["g0"]["accuracy"]["overall"][WEAK[1]]["rate"] == 0.95
    rsi_g3 = metrics["arms"]["rsi"]["3"]
    assert rsi_g3["gate_pass_rate"] == 0.5
    assert rsi_g3["accuracy"]["overall"][WEAK[0]] == dict(
        passed=5, evaluated=19, errors=1, rate=5 / 19,
    )
    assert rsi_g3["accuracy"]["code"][WEAK[0]]["evaluated"] == 4
    assert metrics["arms"]["static"]["3"]["fallbacks"] == 1
    changed = {op["operator"]: op["versions"] for op in metrics["operators"] if op["track"] == "code"}
    assert changed["boundary_budget"]["1"]["change"] == "added"
    assert changed["boundary_budget"]["1"]["gate_pass_rate"] == 0.5
    assert changed["constraint_shift"]["1"]["change"] == "downweighted"
    assert changed["constraint_shift"]["1"]["mean_fitness"] is None
    cases = metrics["top_evolved_cases"]
    assert len(cases) == 5 and all(case["task_id"] in tables for case in cases)
    assert [case["fitness"] for case in cases] == sorted(
        (case["fitness"] for case in cases), reverse=True,
    )
    assert before == {path: path.read_bytes() for path in synthetic_run.rglob("*") if path.is_file()}


def test_partial_checkpoints_and_frontier_discovery(synthetic_run, frontier_eval):
    for pattern in ("*g3_selected.json", "static_g2_selected.json", "rsi_g2_candidates.json",
                    "summary.json", "usage.json"):
        for path in synthetic_run.glob(pattern):
            path.unlink()
    (synthetic_run / "playbooks" / "meta_diff_g2.md").unlink()
    (synthetic_run / "frontier_eval.json").write_bytes(frontier_eval.read_bytes())

    data = summarize_run(synthetic_run)
    assert not data["runner_summary_present"]
    assert list(data["arms"]["rsi"]) == [1, 2]
    assert list(data["arms"]["static"]) == [1]
    assert data["arms"]["rsi"][2]["gate_pass_rate"] is None
    assert data["playbooks"][2]["rationale"] == "Fallback changelog"
    assert data["frontier"]["accuracy"][3]["overall"][FRONTIER[1]]["rate"] == 0.6
    assert data["usage"] == {}
