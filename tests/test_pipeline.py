"""Offline tests for the benchmark pipeline."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import evaluator, frontier_eval, llm_client, runner, sandbox
from src.evaluator import extract_candidate, extract_json_answer, extract_python_code, fidelity_check
from src.evolver import evolve_seed
from src.llm_client import Completion, LLMClient, LLMError, extract_json_object
from src.meta_evolver import evolve_playbook, playbook_diff, validate_meta_playbook
from src.metrics import aggregate_candidates, prompt_novelty, score_task, summarize_scores
from src.schema import ModelEval, Playbook, Task, TaskEvalSummary, TRACKS
from src.verifier_gate import STAGES, run_gate


G0_PLAYBOOK = ROOT / "playbooks" / "playbook_g0.json"
CODE_VERIFIER = """def verify(candidate):
    namespace = {}
    try:
        exec(candidate, namespace)
        valid = namespace["sum_even"]([2, 3, 4, 0]) == 6
        valid &= namespace["sum_even"]([-2, 0, 7]) == -2
        return (True, "ok") if valid else (False, "wrong sum")
    except Exception as exc:
        return False, type(exc).__name__
"""


def exact_verifier(answer: str) -> str:
    return f"""def verify(candidate: str) -> tuple[bool, str]:
    if candidate.strip() == {answer!r}:
        return True, "ok"
    return False, "wrong answer"
"""


@pytest.fixture
def math_task():
    return Task(
        task_id="math_01_g0", seed_id="math_01", track="math", generation=0,
        arm="seed", parent_id=None, operator_used="seed", capability_tag="exact_addition",
        capability_invariants=["Add the given integers exactly", "Return an integer"],
        prompt="What is 6 + 1? Return the integer inside <answer>...</answer>.",
        response_format="json_answer", reference_solution="7", reference_solver_code="print(6 + 1)",
        verifier_code=exact_verifier("7"), decoy_wrong_answers=["6", "8"],
    )


@pytest.fixture
def code_task(math_task):
    return replace(
        math_task, task_id="code_01_g0", seed_id="code_01", track="code", capability_tag="even_sum",
        capability_invariants=["Filter by parity", "Return the sum"],
        prompt="Define sum_even(xs) in a Python code block.", response_format="python_code",
        reference_solution="def sum_even(xs):\n    return sum(x for x in xs if x % 2 == 0)",
        reference_solver_code="", verifier_code=CODE_VERIFIER,
        decoy_wrong_answers=[
            "def sum_even(xs): return sum(xs)",
            "def sum_even(xs): return sum(x for x in xs if x > 0 and x % 2 == 0)",
        ],
    )


@pytest.fixture
def playbook():
    return Playbook.from_dict(json.loads(G0_PLAYBOOK.read_text()))


def test_sandbox_solver_and_verifier(code_task):
    assert sandbox.run_solver("from fractions import Fraction\nprint(Fraction(3, 7))") == (
        True, "3/7\n",
    )
    assert sandbox.run_verifier(CODE_VERIFIER, code_task.reference_solution, "code") == (True, "ok")
    assert sandbox.run_verifier(CODE_VERIFIER, "print(7)", "math")[0] is False
    assert sandbox.run_verifier(CODE_VERIFIER, "import os", "code") == (False, "ValueError")


def test_sandbox_allows_private_instance_state_and_slots():
    candidate = """class Text:
    __slots__ = ("_text",)

    def __init__(self, text):
        self._text = text

    def value(self):
        return self._text
"""
    verifier = """def verify(candidate):
    namespace = {}
    exec(candidate, namespace)
    return namespace["Text"]("hello").value() == "hello", "ok"
"""
    assert sandbox.run_verifier(verifier, candidate, "code") == (True, "ok")


@pytest.mark.parametrize("source", [
    "import os",
    "import subprocess as sp",
    "from pathlib import Path",
    "import socket",
    "import urllib.request",
    "import http",
    "import shutil",
    "import ctypes",
    "import importlib",
    "from math import *",
    "open('data')",
    "__import__('os')",
    "eval('2 + 2')",
    "exec('print(1)')",
    "import random\nrandom._os",
    "object.__subclasses__",
])
def test_sandbox_rejects_unsafe_source(source):
    assert not sandbox.check_safety(source)[0]
    assert not sandbox.run_solver(source)[0]


def test_sandbox_solver_and_verifier_timeout():
    assert sandbox.run_solver("while True: pass", timeout=0.2) == (
        False, "Sandbox timed out after 0.2s",
    )
    assert sandbox.run_verifier("def verify(candidate):\n    while True: pass", "7", "math", 0.2) == (
        False, "Sandbox timed out after 0.2s",
    )


def test_sandbox_limits_memory_and_solver_output():
    if sys.platform == "linux":
        assert sandbox.run_solver("print([0] * 100_000_000)")[1].startswith("MemoryError:")
    passed, reason = sandbox.run_solver("print('a' * 100_000)")
    assert not passed and "output exceeded" in reason


def test_task_round_trip_and_code_gate(code_task):
    assert Task.from_dict(code_task.to_dict()) == code_task
    result = run_gate(code_task)
    assert result.passed and result.failed_stage == ""
    assert result.checks["solver_consistency"] is None
    assert result.checks["parent_rejection"] is None


def test_gate_passes_all_seven_checks(math_task):
    task = replace(math_task, generation=1, parent_id=math_task.task_id, arm="rsi")
    result = run_gate(task.to_dict(), parent_reference_solution="9")
    assert result.passed
    assert result.checks == dict.fromkeys(STAGES, True)


def test_gate_schema_missing_field(math_task):
    data = math_task.to_dict()
    del data["prompt"]
    result = run_gate(data)
    assert result.failed_stage == "schema" and "prompt" in result.details
    assert result.checks["reference_pass"] is None


@pytest.mark.parametrize("changes", [
    {"reference_solver_code": ""},
    {"decoy_wrong_answers": ["8"]},
    {"response_format": "python_code"},
    {"prompt": " "},
    {"generation": True},
    {"generation": 1},
])
def test_gate_schema_invalid_values(math_task, changes):
    assert run_gate(replace(math_task, **changes)).failed_stage == "schema"


@pytest.mark.parametrize("changes", [
    {"reference_solver_code": "import os\nprint(7)"},
    {"verifier_code": "def verify(candidate):\n    exec(candidate)\n    return True, 'ok'"},
    {"verifier_code": "verify = lambda _: (True, 'ok')"},
])
def test_gate_static_safety(math_task, changes):
    assert run_gate(replace(math_task, **changes)).failed_stage == "static_safety"


@pytest.mark.parametrize("solution", ["4", "invalid"])
def test_gate_reference_pass(math_task, solution):
    result = run_gate(replace(math_task, reference_solution=solution))
    assert result.failed_stage == "reference_pass" and result.details == "wrong answer"


@pytest.mark.parametrize(("solver", "detail"), [
    ("print(9)", "stdout failed verification"),
    ("raise ValueError('inconsistent')", "Solver failed"),
    ("pass", "no answer"),
])
def test_gate_solver_consistency(math_task, solver, detail):
    result = run_gate(replace(math_task, reference_solver_code=solver))
    assert result.failed_stage == "solver_consistency" and detail in result.details


def test_gate_solver_and_reference_must_agree(math_task):
    task = replace(math_task, reference_solver_code="print(9)",
                   verifier_code="def verify(x): return x in ('7', '9'), 'verdict'")
    result = run_gate(task)
    assert result.failed_stage == "solver_consistency"
    assert "does not match" in result.details


@pytest.mark.parametrize("trivial", ["", "0", "{}", "pass"])
def test_gate_trivial_rejection(math_task, trivial):
    verifier = f"def verify(x): return x in ('7', {trivial!r}), 'verdict'"
    result = run_gate(replace(math_task, verifier_code=verifier))
    assert result.failed_stage == "trivial_rejection" and repr(trivial) in result.details


def test_gate_rejects_weak_decoys_and_verifier_crashes(math_task):
    result = run_gate(replace(math_task, decoy_wrong_answers=["6", "7"]))
    assert result.failed_stage == "decoy_rejection" and "decoy #2" in result.details
    crashing_verifier = "def verify(x):\n    if x == '8': raise ValueError('crash')\n    return x == '7', 'verdict'"
    result = run_gate(replace(math_task, verifier_code=crashing_verifier))
    assert result.failed_stage == "decoy_rejection" and "did not return a verdict" in result.details


def test_gate_parent_rejection(math_task):
    task = replace(math_task, generation=1, parent_id=math_task.task_id, arm="static")
    result = run_gate(task, "7")
    assert result.failed_stage == "parent_rejection"
    assert all(result.checks[stage] for stage in STAGES[:-1])


def test_gate_timeout_is_a_failure(math_task):
    verifier = "def verify(x):\n    if not x:\n        while True: pass\n    return x == '7', 'verdict'"
    result = run_gate(replace(math_task, verifier_code=verifier), timeout=0.3)
    assert result.failed_stage == "trivial_rejection" and "timed out" in result.details


@pytest.mark.parametrize(("weak", "strong", "difficulty", "discrimination"), [
    (1, 1, 0, 0),
    (0, 1, 0.45, 1),
    (0, 0.25, 1, 1 / 3),
    (0, 0.75, 1, 1),
    (0, 0.125, 0.85, 1 / 6),
    (0, 0, 0.65, 0.3),
    (0, 0.875, 0.65, 1),
    (0.5, 0.5, 1, 0.4),
    (0.6, 0.5, 1, 0.1),
    (1, 0.5, 1, 0),
    (1, 0.75, 1, 0),
])
def test_fitness_formula(weak, strong, difficulty, discrimination):
    metrics = score_task(weak, strong, 0.8, 0.5)
    expected = 0.45 * difficulty + 0.30 * discrimination + 0.15 * 0.8 + 0.10 * 0.5
    assert metrics.difficulty == difficulty
    assert metrics.discrimination == pytest.approx(discrimination)
    assert metrics.slope == strong - weak
    assert metrics.fitness == pytest.approx(expected * (0.5 if strong - weak < -0.25 else 1))
    assert metrics.saturated == (weak == strong == 1)


def test_prompt_novelty_and_aggregates():
    assert prompt_novelty("A B C", "a B D") == 0.5
    assert prompt_novelty(" ", "") == 0
    assert prompt_novelty("a+b", "a-b") == 0.5
    saturated = score_task(1, 1, 1.0, 0.25).to_dict()
    discriminating = score_task(0, 0.5, 1.0, 0.5).to_dict()
    records = [
        dict(track="math", operator="inverse", gate_passed=True, selected=True,
             gate_attempts=[{"passed": False}, {"passed": True}], metrics=saturated),
        dict(track="math", operator="modular", gate_passed=True, selected=False,
             gate_attempts=[{"passed": True}], metrics=discriminating),
        dict(track="logic", operator="csp", gate_passed=False, selected=False,
             gate_attempts=[{"passed": False}], metrics=None),
    ]
    metrics = aggregate_candidates(records)
    assert metrics["per_track"]["math"]["gate_pass_rate"] == 1
    assert metrics["per_track"]["math"]["gate_attempt_pass_rate"] == pytest.approx(2 / 3)
    assert metrics["per_track"]["math"]["saturation_rate"] == 0.5
    assert metrics["per_track"]["math"]["mean_discrimination_slope"] == 0.25
    assert metrics["per_operator"]["math"]["inverse"]["selected"] == 1
    assert metrics["per_track"]["logic"]["saturation_rate"] is None
    assert summarize_scores([])["mean_fitness"] is None


def test_extract_python_uses_last_valid_fence_then_raw():
    response = """We could write:
```python
def f(): return 1
```
Here is the final answer:
```py
def f(): return 2
```
```python
def f(:
```
"""
    assert extract_python_code(response) == "def f(): return 2"
    assert extract_python_code("from math import sqrt\n\ndef f(): return sqrt(4)") == (
        "from math import sqrt\n\ndef f(): return sqrt(4)"
    )
    assert extract_python_code("The answer is def f()") == ""
    assert extract_python_code("```javascript\ndef f(): return 2\n```") == ""


def test_extract_answer_uses_last_tag_then_last_line():
    assert extract_json_answer('<answer>4</answer>\n<answer>\n{"k": 7}\n</answer>') == '{"k": 7}'
    assert extract_json_answer("Interim calculation.\n 3/7\n\n") == "3/7"
    assert extract_json_answer("  \n\n") == ""
    assert extract_candidate("<answer>7</answer>", "json_answer") == "7"


@pytest.mark.parametrize("answer", ['{"k": 7}', "[1, 2]", "7"])
def test_extract_answer_uses_last_valid_json_fence(answer):
    content = f'First guess:\n```json\n8\n```\nFinal:\n```json\n{answer}\n```\n'
    content += "Malformed scratchpad:\n```json\n{bad}\n```\nEnd of response."
    assert extract_candidate(content, "json_answer") == answer
    assert extract_candidate(content + "\n<answer>9</answer>", "json_answer") == "9"


@pytest.mark.parametrize("provider,model", [("codex", "gpt-6.2-sol"), ("gemini", "gemini-4-neon")])
def test_frontier_dispatch_extracts_and_verifies(provider, model, math_task, monkeypatch):
    def call(prompt, model_name, *, effort, timeout):
        assert (prompt, model_name, effort, timeout) == (math_task.prompt, model, "medium", 150.0)
        return "Answer:\n```json\n7\n```\n", ""

    monkeypatch.setattr(frontier_eval, f"_call_{provider}", call)
    monkeypatch.setattr(evaluator, "perf_counter", iter([2.0, 2.375]).__next__)
    label = f"{provider}/{model}"
    result = evaluator._evaluate_model(None, math_task, label, "strong")
    assert result == ModelEval(label, "strong", True, "ok", "7", latency_seconds=0.38)
    legacy = result.to_dict()
    del legacy["latency_seconds"]
    assert ModelEval.from_dict(legacy) == replace(result, latency_seconds=None)


@pytest.mark.parametrize("failure", ["timeout", "missing executable"])
def test_frontier_errors_are_model_errors(failure, math_task, monkeypatch):
    def call(*args, **kwargs):
        if failure == "missing executable":
            raise FileNotFoundError(failure)
        return "", failure

    monkeypatch.setattr(frontier_eval, "_call_codex", call)
    result = evaluator._evaluate_model(None, math_task, "codex/test", "weak")
    assert (result.error, result.passed, result.reason) == (True, False, failure)
    assert result.latency_seconds >= 0


@pytest.mark.parametrize(("score", "verdict", "expected"), [
    (0.64, True, False), (0.65, True, True), (1.0, False, False),
])
def test_fidelity_checks_cutoff_and_supplies_code_evidence(math_task, score, verdict, expected):
    evolved = replace(math_task, reference_solver_code="s" * 6200, verifier_code="v" * 6200)

    class Judge:
        def complete(self, model, messages):
            rubric = messages[0]["content"]
            for criterion in ("capability_invariants", "tie-breaks", "inline worked example",
                              "prompt bounds", "sensitivity-collapsing", "brute-force"):
                assert criterion in rubric
            evidence = json.loads(messages[1]["content"])
            assert evidence["capability_invariants"] == math_task.capability_invariants
            assert evidence["evolved_reference_solver_code"] == "s" * 6000
            assert evidence["evolved_verifier_code"] == "v" * 6000
            result = {"fidelity_score": score, "unambiguous": verdict, "reason": "verdict"}
            return Completion(json.dumps(result), "", "stop")

    assert fidelity_check(math_task, evolved, Judge()) == (score, expected, "verdict")


def test_extract_completion_json():
    assert extract_json_object('{"answer": {"value": 7}}') == {"answer": {"value": 7}}
    assert extract_json_object('Note:\n```json\n{"ok": true}\n```\n') == {"ok": True}
    assert extract_json_object('Invalid {hint}, valid {"ok": 2} after it') == {"ok": 2}
    with pytest.raises(ValueError, match="object"):
        extract_json_object('[{"a": 1}]')
    for invalid_number in ("NaN", "Infinity", "1e999"):
        with pytest.raises(ValueError, match="non-finite"):
            extract_json_object(f'{{"a": {invalid_number}}}')


@pytest.mark.parametrize("max_tokens,retry_tokens", [(4096, 8192), (14000, 14000)])
def test_llm_retries_separate_reasoning_and_record_usage(tmp_path, monkeypatch,
                                                       max_tokens, retry_tokens):
    env_file = tmp_path / ".env"
    env_file.write_text('export PAI_BASE_URL="https://example.invalid/v1"\nPAI_API_KEY=test-only\n')
    for key in ("PAI_BASE_URL", "PAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    waits, budgets = [], []
    monkeypatch.setattr(llm_client, "sleep", waits.append)

    class Response:
        def __init__(self, status, body=None):
            self.status_code = status
            self.body = body

        def json(self):
            return self.body

    usage = dict(prompt_tokens=10, completion_tokens=20,
                 completion_tokens_details={"reasoning_tokens": 12})
    replies = iter([
        Response(503),
        Response(200, {"choices": [{"message": {"content": None, "reasoning_content": "scratch"},
                                    "finish_reason": "length"}], "usage": usage}),
        Response(200, {"choices": [{"message": {"content": "<answer>7</answer>",
                                                "reasoning_content": "scratch test-only"},
                                    "finish_reason": "stop"}], "usage": usage}),
    ])

    def post(url, *, headers, json, timeout, allow_redirects):
        assert url == "https://example.invalid/v1/chat/completions"
        assert headers["Authorization"] == "Bearer test-only"
        assert not allow_redirects
        budgets.append(json["max_tokens"])
        return next(replies)

    monkeypatch.setattr(requests, "post", post)
    client = LLMClient(env_file)
    reply = client.complete("model", [], max_tokens=max_tokens)
    assert reply == Completion("<answer>7</answer>", "scratch [redacted]", "stop")
    assert waits == [1] and budgets == [max_tokens, max_tokens, retry_tokens]
    counts = client.usage_stats["by_model"]["model"]
    assert counts["requests"] == 3 and counts["responses"] == 2
    assert counts["total_tokens"] == 60 and counts["reasoning_tokens"] == 24
    assert counts["latency_seconds"] >= 0


def test_llm_timeout_diagnostics_omit_sensitive_data(monkeypatch):
    monkeypatch.setenv("PAI_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("PAI_API_KEY", "secret-test-value")

    def post(*args, **kwargs):
        raise requests.Timeout("secret-test-value")

    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(LLMError, match="Timeout") as error:
        LLMClient(max_retries=0).complete("model", [])
    assert "secret-test-value" not in str(error.value)


def update_playbook(playbook):
    proposal = deepcopy(playbook.to_dict())
    proposal.update(version=playbook.version + 1, parent_version=playbook.version,
                    changelog="Increase the weight for algorithms with stronger parent rejection.")
    return proposal


def test_g0_playbook_validity(playbook):
    assert playbook.version == 0 and playbook.parent_version is None
    assert set(playbook.tracks) == set(TRACKS)
    assert all(3 <= len(track.operators) <= 4 for track in playbook.tracks.values())
    assert Playbook.from_dict(playbook.to_dict()) == playbook


def test_v2_g0_playbook_validity():
    data = json.loads((ROOT / "playbooks" / "playbook_v2_g0.json").read_text())
    playbook = Playbook.from_dict(data)
    assert playbook.version == 0 and playbook.parent_version is None
    assert set(playbook.tracks) == set(TRACKS)
    assert all(len(track.operators) == 3 for track in playbook.tracks.values())
    assert playbook.to_dict() == data


@pytest.mark.parametrize("damage", [
    lambda p: p["tracks"].pop("math"),
    lambda p: p["tracks"]["logic"].update(operators=[]),
    lambda p: p["tracks"]["code"]["operators"][0].update(weight=float("nan")),
    lambda p: p["tracks"]["code"]["operators"][0].update(weight=True),
    lambda p: p["tracks"]["code"]["operators"].append(p["tracks"]["code"]["operators"][0]),
    lambda p: p["tracks"]["code"].update(difficulty_guidance=""),
    lambda p: p.update(version=2, parent_version=1),
    lambda p: p.update(extra=True),
])
def test_meta_rejects_malformed_playbook(playbook, damage):
    proposal = update_playbook(playbook)
    damage(proposal)
    with pytest.raises(ValueError):
        validate_meta_playbook(proposal, playbook)


def test_playbook_diff_reports_precise_changes(playbook):
    proposal = update_playbook(playbook)
    proposal["global_guardrails"].append("Use deterministic tie-breaks.")
    operators = proposal["tracks"]["code"]["operators"]
    operators[0].update(weight=1.5, instructions="Test the counterexample first.")
    removed = operators.pop()
    operators.append(removed | {"name": "symmetric_witness", "weight": 0.5})
    updated = validate_meta_playbook(proposal, playbook)
    diff = playbook_diff(playbook, updated)
    assert "G0 → G1" in diff and proposal["changelog"] in diff
    assert "Added `symmetric_witness` (weight 0.5)" in diff and f"Removed `{removed['name']}`" in diff
    assert "`constraint_shift` weight" in diff and "Before: 1.0" in diff and "After: 1.5" in diff
    assert "After: Test the counterexample first." in diff and "Use deterministic tie-breaks." in diff


def test_meta_fallback_writes_both_artifacts(tmp_path, playbook):
    class MalformedClient:
        def complete(self, model, messages, **kwargs):
            return Completion('{"version": 1}', "", "stop")

    updated = evolve_playbook(playbook, {}, MalformedClient(), model="offline", outdir=tmp_path)
    assert updated.parent_version == 0 and updated.version == 1
    assert updated.tracks == playbook.tracks
    assert "rejected meta-evolution" in updated.changelog
    assert Playbook.from_dict(json.loads((tmp_path / "playbook_g1.json").read_text())) == updated
    assert updated.changelog in (tmp_path / "meta_diff_g1.md").read_text()


def test_offline_runner_repairs_syncs_selects_and_resumes(tmp_path, math_task, monkeypatch):
    class OfflineClient:
        calls = []
        rejected_once = False

        def __init__(self, *, initial_usage):
            self.usage_stats = initial_usage or {"total": {"requests": 0}}

        def complete(self, model, messages, **kwargs):
            self.calls.append((model, messages[-1]["content"]))
            self.usage_stats["total"]["requests"] += 1
            if model == "evolver":
                parent = json.loads(messages[1]["content"])["parent"]
                slot = sum(call_model == "evolver" for call_model, _ in self.calls)
                answer = str(10 + slot)
                if not self.rejected_once:
                    data = {"new_prompt": "missing other fields"}
                    self.rejected_once = True
                else:
                    data = dict(
                        new_prompt=f"Evaluate this coupled sum. The exact total is {answer}. "
                                   "Return <answer>...</answer>.",
                        new_reference_solution=parent["reference_solution"],
                        new_reference_solver_code=f"print({answer})",
                        new_verifier_code=exact_verifier(answer),
                        new_decoy_wrong_answers=["2", "3"],
                    )
                return Completion(json.dumps(data), "reasoning", "stop")
            if model == "judge":
                return Completion('{"fidelity_score": 0.9, "unambiguous": true, "reason": "Clear"}',
                                  "", "stop")
            if model == "meta":
                payload = json.loads(messages[-1]["content"])
                current = Playbook.from_dict(payload["playbook"])
                proposal = update_playbook(current)
                proposal["tracks"]["math"]["operators"][0]["weight"] = 1.7
                return Completion(json.dumps(proposal), "", "stop")

            prompt = messages[-1]["content"]
            if prompt == math_task.prompt:
                answer = "7"
            else:
                answer = prompt.split("total is ")[-1].split(".")[0] if model == "strong" else "3"
            return Completion(f"<answer>{answer}</answer>", "Private reasoning", "stop")

    monkeypatch.setattr(runner, "LLMClient", OfflineClient)
    seeds = tmp_path / "fixture.json"
    seeds.write_text(json.dumps([math_task.to_dict()]))
    outdir = tmp_path / "run"
    args = [
        "--seeds", str(seeds), "--playbook", str(G0_PLAYBOOK), "--outdir", str(outdir),
        "--generations", "2", "--candidates-per-seed", "2", "--evolver-model", "evolver",
        "--meta-model", "meta", "--judge-model", "judge", "--weak-models", "weak",
        "--strong-models", "strong", "--workers", "2",
    ]
    assert runner.main(args) == 0
    assert any("Gate diagnostic:" in message for _, message in OfflineClient.calls)
    assert any(name == "meta" for name, _ in OfflineClient.calls)
    for arm in ("rsi", "static"):
        for generation in (1, 2):
            selection = json.loads((outdir / f"{arm}_g{generation}_selected.json").read_text())
            assert selection["playbook_version"] == (generation - 1 if arm == "rsi" else 0)
            assert selection["options"]["adaptive_candidates"] is False
            assert selection["options"]["adaptive_threshold"] == 0.55
            chosen = selection["tasks"][0]
            assert not chosen["fallback"]
            assert chosen["task"]["generation"] == generation
            assert chosen["metrics"]["p_strong"] == 1 and chosen["metrics"]["p_weak"] == 0
            candidates = json.loads((outdir / f"{arm}_g{generation}_candidates.json").read_text())
            assert len(candidates["candidates"]) == 2
            assert sum(candidate["selected"] for candidate in candidates["candidates"]) == 1
            assert all(candidate["auto_synced_reference"] for candidate in candidates["candidates"])
            assert chosen["metrics"]["fitness"] == max(
                candidate["metrics"]["fitness"] for candidate in candidates["candidates"]
            )
    assert (outdir / "playbooks" / "meta_diff_g1.md").is_file()
    legacy_checkpoint = outdir / "rsi_g1_selected.json"
    legacy = json.loads(legacy_checkpoint.read_text())
    del legacy["options"]["adaptive_candidates"]
    del legacy["options"]["adaptive_threshold"]
    legacy_checkpoint.write_text(json.dumps(legacy))
    usage = (outdir / "usage.json").read_text()
    assert runner.main(args + ["--resume"]) == 0
    assert (outdir / "usage.json").read_text() == usage
    assert json.loads((outdir / "summary.json").read_text())["g0"]["saturation_rate"] == 1


def test_runner_filters_seed_ids_and_retains_frontier_errors(tmp_path, math_task, monkeypatch):
    other_math = replace(math_task, seed_id="math_02", task_id="math_02_g0", prompt="Add 5 and 2.")
    logic = replace(math_task, seed_id="logic_01", task_id="logic_01_g0", track="logic")
    seeds = tmp_path / "fixture.json"
    seeds.write_text(json.dumps([task.to_dict() for task in (math_task, other_math, logic)]))
    outdir = tmp_path / "run"

    def call_codex(prompt, model, **kwargs):
        return ("", "timed out") if prompt == other_math.prompt else ("<answer>7</answer>", "")

    class OfflineClient:
        usage_stats = {}

    monkeypatch.setattr(runner, "LLMClient", lambda **kwargs: OfflineClient())
    monkeypatch.setattr(frontier_eval, "_call_codex", call_codex)
    monkeypatch.setattr(frontier_eval, "_call_gemini", lambda *args, **kwargs: ("<answer>7</answer>", ""))
    assert runner.main([
        "--seeds", str(seeds), "--seed-ids", "logic_01", "math_02", "--limit-per-track", "1",
        "--playbook", str(G0_PLAYBOOK), "--outdir", str(outdir), "--generations", "0",
        "--weak-models", "codex/test", "--strong-models", "gemini/test",
    ]) == 0
    entries = json.loads((outdir / "g0_eval.json").read_text())["tasks"]
    assert [entry["task"]["seed_id"] for entry in entries] == ["math_02", "logic_01"]
    assert entries[0]["metrics"] is None
    assert entries[0]["evaluation"]["model_evals"][0]["error"] is True
    assert entries[1]["metrics"]["saturated"] is True
    with pytest.raises(ValueError, match="Unknown seed IDs: typo"):
        runner._load_seeds(seeds, None, ["typo"])


@pytest.mark.parametrize(("first_outcome", "first_calls"), [
    ("passes", ["generate", "judge", "weak", "strong"]),
    ("gate_failure", ["generate"]),
    ("judge_failure", ["generate", "judge"]),
    ("ladder_error", ["generate", "judge", "weak", "strong"]),
    ("below_threshold", ["generate", "judge", "weak", "strong"]),
    ("saturated", ["generate", "judge", "weak", "strong"]),
])
def test_adaptive_candidates_evaluates_first_slot_before_budgeting(playbook, math_task,
                                                                 first_outcome, first_calls):
    evolver_model = "evolver:nothink" if first_outcome == "saturated" else "evolver"
    threshold = {"saturated": 0.0, "below_threshold": 0.60}.get(first_outcome, 0.55)
    calls = []
    directives = []

    class OfflineClient:
        slot = 0

        def complete(self, model, messages, **kwargs):
            if model == evolver_model:
                calls.append("generate")
                self.slot += 1
                payload = json.loads(messages[1]["content"])
                directives.append(payload["difficulty_directive"])
                assert kwargs["max_tokens"] == (8192 if model.endswith(":nothink") else 14000)
                if self.slot == 1 and first_outcome == "gate_failure":
                    return Completion("{}", "", "stop")
                answer = str(7 + self.slot)
                proposal = dict(
                    new_prompt=f"Compute 6 + {1 + self.slot}. Return <answer>...</answer>.",
                    new_reference_solution=answer,
                    new_reference_solver_code=f"print({answer})",
                    new_verifier_code=exact_verifier(answer),
                    new_decoy_wrong_answers=["2", "3"],
                )
                return Completion(json.dumps(proposal), "", "stop")
            calls.append(model)
            if model == "judge":
                accepted = self.slot != 1 or first_outcome != "judge_failure"
                verdict = dict(fidelity_score=0.95, unambiguous=accepted, reason="verdict")
                return Completion(json.dumps(verdict), "", "stop")
            correct = model == "strong"
            if self.slot == 1:
                if first_outcome == "ladder_error" and model == "strong":
                    raise LLMError("temporary model error")
                if first_outcome == "below_threshold":
                    correct = False
                if first_outcome == "saturated":
                    correct = True
            answer = 7 + self.slot if correct else 3
            return Completion(f"<answer>{answer}</answer>", "", "stop")

    parent_evaluation = TaskEvalSummary(math_task.task_id, [
        ModelEval("weak", "weak", False, "wrong"), ModelEval("strong", "strong", False, "wrong"),
    ])
    result = evolve_seed(
        math_task, parent_evaluation, playbook, OfflineClient(), generation=1, arm="rsi",
        evolver_model=evolver_model, judge_model="judge", weak_models=["weak"],
        strong_models=["strong"], adaptive_candidates=True,
        adaptive_threshold=threshold,
        max_workers=1, max_repair_attempts=0,
    )
    assert not result.fallback
    if first_outcome == "passes":
        assert calls == first_calls
        assert len(result.candidates) == 1 and result.candidates[0]["selected"]
    else:
        assert calls == first_calls + ["generate", "judge", "weak", "strong"]
        first, second = result.candidates
        assert (first["slot"], second["slot"]) == (1, 2)
        assert first["operator"] != second["operator"]
        assert second["selected"]
        if first_outcome == "below_threshold":
            assert first["metrics"]["fitness"] < threshold
    if first_outcome == "saturated":
        assert "SATURATION ALERT" in directives[1]


def test_offline_evolution_falls_back_when_verifier_accepts_parent(playbook, math_task):
    class InvalidEvolver:
        def complete(self, model, messages, **kwargs):
            data = {
                "new_prompt": math_task.prompt,
                "new_reference_solution": math_task.reference_solution,
                "new_reference_solver_code": math_task.reference_solver_code,
                "new_verifier_code": math_task.verifier_code,
                "new_decoy_wrong_answers": math_task.decoy_wrong_answers,
            }
            return Completion(json.dumps(data), "", "stop")

    evaluation = TaskEvalSummary(math_task.task_id, [])
    evolved = evolve_seed(
        math_task, evaluation, playbook, InvalidEvolver(), generation=1, arm="static",
        evolver_model="evolver", judge_model="judge", weak_models=["weak"],
        strong_models=["strong"], candidates_per_seed=1,
    )
    assert evolved.fallback and evolved.task == math_task and evolved.evaluation == evaluation
    assert "parent_rejection" in evolved.fallback_reason
    assert len(evolved.candidates[0]["gate_attempts"]) == 3
    assert all(not attempt["auto_synced_reference"]
               for attempt in evolved.candidates[0]["gate_attempts"])


def test_gate_rejects_tagged_reference_and_verifier_expecting_tags(math_task):
    tagged_ref = replace(math_task, reference_solution="<answer>7</answer>")
    res1 = run_gate(tagged_ref)
    assert not res1.passed and res1.failed_stage == "reference_pass"

    tag_requiring_verifier = (
        "def verify(candidate: str) -> tuple[bool, str]:\n"
        "    if candidate.strip() == '<answer>7</answer>':\n"
        "        return True, 'ok'\n"
        "    return False, 'expected answer tags'\n"
    )
    res2 = run_gate(replace(math_task, verifier_code=tag_requiring_verifier))
    assert not res2.passed and res2.failed_stage == "reference_pass"


def test_sandbox_allows_future_annotations_only():
    ok, _ = sandbox.check_safety("from __future__ import annotations\ndef f(x: int) -> int:\n    return x\n")
    assert ok
    bad, _ = sandbox.check_safety("from __future__ import braces\n")
    assert not bad
    passed, reason = sandbox.run_verifier(
        "def verify(c: str) -> tuple[bool, str]:\n"
        "    ns = {}\n    exec(c, ns)\n    return (ns['f'](3) == 3, 'ok')\n",
        "from __future__ import annotations\ndef f(x: int) -> int:\n    return x\n",
        "code",
    )
    assert passed and reason == "ok"
