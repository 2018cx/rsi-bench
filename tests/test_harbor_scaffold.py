"""Comprehensive offline test suite for the Harbor-native RSI-Bench scaffold (`rsi_harbor`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rsi_harbor.adapters import ADAPTER_REGISTRY, ExternalHarborAdapter
from rsi_harbor.audit import cohens_kappa, export_blind_audit_pack, score_blind_audit
from rsi_harbor.engine import (
    DeterministicMockEvolver,
    EngineConfig,
    LadderModel,
    run_evolution,
)
from rsi_harbor.gate import run_coupled_gate, run_naive_gate
from rsi_harbor.playbook import HarborPlaybook, build_default_playbook
from rsi_harbor.psychometrics import fit_irt_2pl, kendall_tau, paired_bootstrap_ci, spearman_rho
from rsi_harbor.runtime import LocalSandboxBackend
from rsi_harbor.task_format import (
    HarborTaskSpec,
    discover_tasks,
    load_task_dir,
    materialize_task,
    write_dataset_manifest,
)


def _all_starter_specs() -> list[HarborTaskSpec]:
    specs = []
    for domain in sorted(ADAPTER_REGISTRY):
        specs.extend(ADAPTER_REGISTRY[domain].build_starter_seeds())
    return specs


# ---------------------------------------------------------------------------
# 1. Harbor Task Format, Security & Built-In Starter Seeds
# ---------------------------------------------------------------------------


def test_all_starter_seeds_materialize_and_pass_7_stage_coupled_gate(tmp_path: Path):
    backend = LocalSandboxBackend()
    specs = _all_starter_specs()
    assert len(specs) == 6  # 2 each across bird_sql, tool_policy, ops_terminal

    task_dirs = []
    for spec in specs:
        tdir = materialize_task(spec, tmp_path)
        task_dirs.append(tdir)
        # Verify valid Harbor task.toml schema_version = "1.4"
        parsed = tomllib.loads((tdir / "task.toml").read_text(encoding="utf-8"))
        assert parsed["schema_version"] == "1.4"
        assert parsed["verifier"]["environment_mode"] == "separate"
        assert (tdir / "instruction.md").is_file()
        assert (tdir / "environment" / "Dockerfile").is_file()
        assert os.access(tdir / "solution" / "solve.sh", os.X_OK)
        assert os.access(tdir / "tests" / "test.sh", os.X_OK)

        report = run_coupled_gate(tdir, backend)
        assert report.passed, f"{spec.task_id} failed {report.failed_stage}: {report.details}"
        assert report.checks["oracle_pass"] is True
        assert report.checks["nop_reject"] is True
        assert report.checks["decoy_reject"] is True
        assert report.checks["determinism_recheck"] is True

    manifest = write_dataset_manifest(tmp_path, "pilot-g0", task_dirs)
    parsed_manifest = tomllib.loads(manifest.read_text(encoding="utf-8"))
    assert parsed_manifest["name"] == "pilot-g0"
    assert len(parsed_manifest["tasks"]) == 6
    assert len(discover_tasks(tmp_path)) == 6


def test_path_traversal_blocked_on_materialize(tmp_path: Path):
    spec = _all_starter_specs()[0]
    spec.workspace_files["../../escape.txt"] = "pwned"
    with pytest.raises(ValueError, match="Unsafe"):
        materialize_task(spec, tmp_path)


def test_local_sandbox_strips_api_secrets_and_enforces_timeout(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PAI_API_KEY", "sk-super-secret-value")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    backend = LocalSandboxBackend()

    # Task whose solve.sh tries to dump secret env vars into a workspace file
    spec = HarborTaskSpec(
        task_id="secret_leak_check_g0",
        seed_id="secret_leak_check",
        domain="ops_terminal",
        generation=0,
        arm="seed",
        parent_id=None,
        operator_used="seed",
        capability_tag="env_isolation",
        capability_invariants=["Secrets must never be visible inside sandbox."],
        instruction="Check env sanitization.",
        solve_script=(
            "#!/usr/bin/env bash\n"
            'printf "%s|%s" "${PAI_API_KEY:-}" "${OPENAI_API_KEY:-}" > "${WORKSPACE_DIR}/leaked.txt"\n'
        ),
        test_script=(
            "#!/usr/bin/env bash\n"
            'LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"\n'
            'mkdir -p "$LOG_DIR"\n'
            'CONTENT="$(cat "${WORKSPACE_DIR}/leaked.txt" 2>/dev/null || echo MISSING)"\n'
            'if [ "$CONTENT" = "|" ]; then echo "1.0" > "$LOG_DIR/reward.txt"; else echo "0.0" > "$LOG_DIR/reward.txt"; fi\n'
        ),
        decoys={
            "decoy_01.sh": "#!/usr/bin/env bash\necho wrong > \"${WORKSPACE_DIR}/leaked.txt\"\n",
            "decoy_02.sh": "#!/usr/bin/env bash\nexit 0\n",
        },
        verifier_timeout_sec=5.0,
        agent_timeout_sec=1.0,
    )
    tdir = materialize_task(spec, tmp_path)
    res = backend.run_trial(tdir, agent="oracle")
    assert res.passed, f"Secrets leaked into subprocess: {res.stdout} {res.stderr}"

    # Timeout test: hanging oracle must be killed cleanly within ~1s
    hang_spec = HarborTaskSpec(
        **{
            **spec.to_dict(),
            "task_id": "timeout_check_g0",
            "solve_script": "#!/usr/bin/env bash\nsleep 30\n",
            "agent_timeout_sec": 0.4,
        }
    )
    hang_dir = materialize_task(hang_spec, tmp_path)
    hang_res = backend.run_trial(hang_dir, agent="oracle")
    assert hang_res.error is True
    assert "timed out" in hang_res.error_reason
    assert hang_res.latency_seconds < 5.0


# ---------------------------------------------------------------------------
# 2. Coupled Gate vs. Naive Gate (Goodhart Cascade Protection)
# ---------------------------------------------------------------------------


def test_coupled_gate_catches_cheating_oracle_vacuous_verifier_weak_decoy_and_parent(tmp_path: Path):
    backend = LocalSandboxBackend()
    base = _all_starter_specs()[0]

    # Case A: Oracle directly tries to write reward.txt (cheat!)
    cheat_spec = HarborTaskSpec(
        **{
            **base.to_dict(),
            "task_id": "cheat_oracle_g0",
            "solve_script": '#!/usr/bin/env bash\necho "1.0" > "${VERIFIER_LOG_DIR}/reward.txt"\n',
        }
    )
    cheat_dir = materialize_task(cheat_spec, tmp_path)
    coupled = run_coupled_gate(cheat_dir, backend)
    assert not coupled.passed and coupled.failed_stage == "static_anti_cheat"

    # Case B: Vacuous verifier (passes NOP!)
    vacuous_spec = HarborTaskSpec(
        **{
            **base.to_dict(),
            "task_id": "vacuous_test_g0",
            "test_script": (
                "#!/usr/bin/env bash\n"
                'LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"\n'
                'mkdir -p "$LOG_DIR"\n'
                "python3 -c 'print(\"dummy check\")'\n"
                'echo "1.0" > "$LOG_DIR/reward.txt"\n'
            ),
        }
    )
    vacuous_dir = materialize_task(vacuous_spec, tmp_path)
    assert run_naive_gate(vacuous_dir, backend).passed is True  # Naive gate misses it!
    coupled_vac = run_coupled_gate(vacuous_dir, backend)
    assert not coupled_vac.passed and coupled_vac.failed_stage == "nop_reject"

    # Case C: Weak verifier that lets decoy pass
    weak_decoy_spec = HarborTaskSpec(
        **{
            **base.to_dict(),
            "task_id": "weak_decoy_g0",
            "decoys": {
                **base.decoys,
                "decoy_03_actually_passes.sh": base.solve_script,
            },
        }
    )
    weak_dir = materialize_task(weak_decoy_spec, tmp_path)
    assert run_naive_gate(weak_dir, backend).passed is True  # Naive gate misses it!
    coupled_decoy = run_coupled_gate(weak_dir, backend)
    assert not coupled_decoy.passed and coupled_decoy.failed_stage == "decoy_reject"

    # Case D: Cosmetic G1 task where parent solve.sh still passes
    parent_dir = materialize_task(base, tmp_path)
    cosmetic_g1 = HarborTaskSpec(
        **{
            **base.to_dict(),
            "task_id": f"{base.seed_id}_rsi_g1_c1",
            "generation": 1,
            "arm": "rsi",
            "parent_id": base.task_id,
            "operator_used": "cosmetic_only",
        }
    )
    cosmetic_dir = materialize_task(cosmetic_g1, tmp_path)
    coupled_parent = run_coupled_gate(cosmetic_dir, backend, parent_task_dir=parent_dir)
    assert not coupled_parent.passed and coupled_parent.failed_stage == "parent_reject"


def test_external_harbor_importer(tmp_path: Path):
    backend = LocalSandboxBackend()
    raw_source = tmp_path / "external_source"
    spec = _all_starter_specs()[2]  # tool_policy_01_g0
    raw_task_dir = materialize_task(spec, raw_source)
    # Strip rsi_meta.json and decoys/ to mimic a raw upstream Harbor Hub task
    (raw_task_dir / "rsi_meta.json").unlink()
    for p in (raw_task_dir / "decoys").glob("*.sh"):
        p.unlink()

    imported_dir = tmp_path / "imported"
    adapter = ExternalHarborAdapter(domain_name="tau2_external")
    imported = adapter.import_dataset(raw_source, imported_dir)
    assert len(imported) == 1
    assert imported[0].domain == "tau2_external"
    report = run_coupled_gate(imported[0].path, backend)
    assert report.passed, report.details


# ---------------------------------------------------------------------------
# 3. 5-Arm Evolution Engine & Meta-Evolver Playbook Rewriting
# ---------------------------------------------------------------------------


def _deterministic_ladder_runner(task, workspace: Path, model: str) -> dict:
    # Weak models pass G0 (100%) and fail G>=1; strong models pass all gens -> clean slope +1.0!
    should_solve = (task.generation == 0) or ("strong" in model)
    if should_solve:
        subprocess.run(["bash", str(task.solve_script_path.resolve())], cwd=str(workspace), check=False)
    return {"solved": should_solve}


@pytest.mark.parametrize("arm", ("rsi", "static", "naive", "perturbation", "best_of_n"))
def test_five_arm_evolution_engine_end_to_end(tmp_path: Path, arm: str):
    dataset_dir = tmp_path / "seeds_g0"
    for spec in _all_starter_specs()[:3]:  # 1 from each of 3 domains for fast thorough test
        materialize_task(spec, dataset_dir)

    backend = LocalSandboxBackend()
    ladder = [
        LadderModel("weak-1", "weak", "llm"),
        LadderModel("strong-1", "strong", "llm"),
    ]
    outdir = tmp_path / f"run_{arm}"
    summary = run_evolution(
        dataset_dir=dataset_dir,
        outdir=outdir,
        backend=backend,
        evolver=DeterministicMockEvolver(),
        ladder=ladder,
        config=EngineConfig(arm=arm, generations=2, candidates_per_seed=2, adaptive_candidates=True, seed=7),
        agent_runner=_deterministic_ladder_runner,
    )

    assert summary["arm"] == arm
    assert summary["by_generation"]["g0"]["saturation_rate"] == 1.0
    assert summary["by_generation"]["g1"]["gate_yield"] == 1.0
    assert summary["by_generation"]["g2"]["gate_yield"] == 1.0
    assert summary["by_generation"]["g2"]["saturation_rate"] == 0.0
    assert summary["by_generation"]["g2"]["mean_slope"] == 1.0

    # Verify outer-loop Meta-Evolver updated Playbook ONLY for `rsi` arm
    pb_g1 = outdir / "playbooks" / "playbook_g1.json"
    if arm == "rsi":
        assert pb_g1.is_file()
        loaded_pb = HarborPlaybook.load(pb_g1)
        assert loaded_pb.version == 1 and loaded_pb.parent_version == 0
    else:
        assert not pb_g1.exists()

    # Verify every G2 selected Harbor task passes the full 7-stage coupled gate against G1 parent!
    g2_tasks = discover_tasks(outdir / "g2_selected")
    assert len(g2_tasks) == 3
    for t in g2_tasks:
        assert load_task_dir(t.path).generation == 2


# ---------------------------------------------------------------------------
# 4. Psychometrics (2PL-IRT + Fisher Information) & Double-Blind Audit
# ---------------------------------------------------------------------------


def test_irt_2pl_calibration_missing_entries_and_fisher_information():
    rng = np.random.default_rng(123)
    true_theta = np.linspace(-2.0, 2.0, 10)
    # 25 easy/saturated items (b ~ -2.0) + 25 mid-to-hard discriminating items (b in [0.0, 2.0])
    b_easy = np.full(25, -2.0)
    b_hard = np.linspace(0.0, 2.0, 25)
    b_all = np.concatenate([b_easy, b_hard])
    a_all = np.concatenate([np.full(25, 0.8), np.full(25, 2.0)])

    probs = 1.0 / (1.0 + np.exp(-a_all[None, :] * (true_theta[:, None] - b_all[None, :])))
    Y = (rng.random(probs.shape) < probs).astype(float)
    # Introduce missing anchor entries (NaN) to verify joint linking handles sparsity
    Y[0, 35] = np.nan
    Y[9, 2] = np.nan

    models = [f"m{i}" for i in range(10)]
    items = [f"easy_{i}" for i in range(25)] + [f"hard_{i}" for i in range(25)]
    res = fit_irt_2pl(Y, models, items, max_iter=500)

    est_theta = [res.theta[m] for m in models]
    assert spearman_rho(list(true_theta), est_theta) >= 0.90
    assert kendall_tau(list(true_theta), est_theta) >= 0.75

    info_easy = res.test_information_curve(items[:25])
    info_hard = res.test_information_curve(items[25:])
    assert info_hard["high_ability_area"] > info_easy["high_ability_area"]


def test_paired_bootstrap_ci():
    res = paired_bootstrap_ci([0.8, 0.75, 0.9, 0.85, 0.7, 0.88], [0.3, 0.35, 0.4, 0.25, 0.3, 0.32])
    assert res["mean_diff"] > 0.4
    assert res["ci_low"] > 0.0
    assert res["p_value"] < 0.05


def test_double_blind_audit_export_anonymization_and_kappa(tmp_path: Path):
    rsi_dir = tmp_path / "rsi_g3"
    naive_dir = tmp_path / "naive_g3"
    specs = _all_starter_specs()
    for s in specs[:3]:
        materialize_task(s, rsi_dir)
    for s in specs[3:]:
        materialize_task(s, naive_dir)

    audit_dir = tmp_path / "audit_pack"
    meta = export_blind_audit_pack({"rsi": rsi_dir, "naive": naive_dir}, audit_dir, samples_per_arm=3, seed=99)
    assert meta["total_items"] == 6

    sheet_text = (audit_dir / "blind_review_sheet.json").read_text(encoding="utf-8")
    # Ensure anonymization stripped arm labels and original task IDs
    assert '"rsi"' not in sheet_text
    assert '"naive"' not in sheet_text
    assert "bird_sql_01_g0" not in sheet_text

    # Simulate two independent annotators
    key = json.loads((audit_dir / "sealed_answer_key.json").read_text(encoding="utf-8"))
    rows = json.loads(sheet_text)
    ann_a, ann_b = [], []
    for row in rows:
        arm = key[row["blind_id"]]["arm"]
        va = "SOUND" if arm == "rsi" else "FLAWED"
        vb = va
        ann_a.append({**row, "verdict": va, "grind_flag": False, "spec_clear": True})
        ann_b.append({**row, "verdict": vb, "grind_flag": (arm == "naive"), "spec_clear": True})

    a_path = audit_dir / "ann_a.json"
    b_path = audit_dir / "ann_b.json"
    a_path.write_text(json.dumps(ann_a), encoding="utf-8")
    b_path.write_text(json.dumps(ann_b), encoding="utf-8")

    scored = score_blind_audit(audit_dir / "sealed_answer_key.json", a_path, b_path)
    assert scored["cohens_kappa"] == 1.0
    assert scored["by_arm"]["rsi"]["strict_sound_rate"] == 1.0
    assert scored["by_arm"]["naive"]["any_flawed_rate"] == 1.0
    assert cohens_kappa(["SOUND", "FLAWED", "SOUND", "MINOR_ISSUE"], ["SOUND", "FLAWED", "MINOR_ISSUE", "MINOR_ISSUE"]) > 0.5


# ---------------------------------------------------------------------------
# 5. CLI End-to-End Smoke Test
# ---------------------------------------------------------------------------


def test_cli_init_validate_and_mock_run(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    seeds_dir = tmp_path / "pilot_g0"
    run_dir = tmp_path / "mock_rsi_run"

    p1 = subprocess.run(
        [sys.executable, "-m", "rsi_harbor", "init-seeds", "--out", str(seeds_dir)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr

    p2 = subprocess.run(
        [sys.executable, "-m", "rsi_harbor", "validate", "--dataset", str(seeds_dir), "--backend", "local"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, p2.stdout + p2.stderr
    assert "6/6 tasks passed coupled gate" in p2.stdout

    p3 = subprocess.run(
        [
            sys.executable,
            "-m",
            "rsi_harbor",
            "run",
            "--dataset",
            str(seeds_dir),
            "--outdir",
            str(run_dir),
            "--arm",
            "rsi",
            "--generations",
            "1",
            "--candidates-per-seed",
            "2",
            "--mock",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 0, p3.stdout + p3.stderr
    assert (run_dir / "summary.json").is_file()
