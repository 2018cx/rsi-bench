# RSI-Bench × Harbor Collaborator Guide

`rsi_harbor/` is a **Harbor-native dual-loop self-evolving benchmark engine** built on top of the standard `harbor-framework/harbor` (`schema_version = "1.4"`) task layout.

It lets collaborators work **vertically by benchmark domain** (e.g., `bird_sql`, `tool_policy`, `ops_terminal`, `tau2-bench`, `BFCL`, `Terminal-Bench`) while sharing **one unified 7-stage harness-coupled gate, 5-arm ablation engine, 2PL-IRT psychometrics suite, and double-blind audit pipeline**.

---

## 1. Standard Harbor Task Layout

Every G0 seed and evolved G(t) task is materialized atomically as a standard Harbor task directory runnable directly with `harbor run -p <task_dir>` (Docker/Daytona/Modal) OR our zero-Docker `LocalSandboxBackend`:

```text
<task_id>/
├── task.toml               # Harbor schema_version = "1.4", verifier environment_mode = "separate"
├── instruction.md          # Task prompt shown to evaluated agents
├── environment/
│   ├── Dockerfile          # Container spec for Harbor CLI execution
│   └── workspace/          # Clean initial workspace files/DBs/configs copied into every trial
├── solution/
│   └── solve.sh            # Oracle solution (executable)
├── tests/
│   └── test.sh             # Verifier writing scalar reward (0.0/1.0) to $VERIFIER_LOG_DIR/reward.txt
├── decoys/
│   ├── decoy_01.sh         # Plausible wrong solution #1 (MUST fail tests/test.sh)
│   └── decoy_02.sh         # Plausible wrong solution #2 (MUST fail tests/test.sh)
└── rsi_meta.json           # Lineage metadata (seed_id, domain, generation, arm, parent_id, operator_used)
```

---

## 2. Quickstart (2 Minutes, Zero Docker Required)

```bash
# 1. Materialize all 6 built-in Harbor starter seeds (bird_sql, tool_policy, ops_terminal)
.venv/bin/python -m rsi_harbor init-seeds --out runs/pilot_g0

# 2. Run the 7-stage End-to-End Harness-Coupled Gate on all 6 tasks
.venv/bin/python -m rsi_harbor validate --dataset runs/pilot_g0 --backend local

# 3. Smoke-test the full RSI evolution loop offline (zero API cost)
.venv/bin/python -m rsi_harbor run \
  --dataset runs/pilot_g0 \
  --outdir runs/pilot_mock_rsi \
  --arm rsi \
  --generations 2 \
  --candidates-per-seed 2 \
  --mock
```

When running on a Docker / Daytona / Modal host with `harbor` installed (`uv tool install harbor`), switch `--backend local` to `--backend harbor-cli --env-type docker` and pass real `--agent` (`codex`, `claude-code`, `openhands`) and public model IDs (`--weak-models`, `--strong-models`).

---

## 3. How to Onboard Your Benchmark Vertical (Collaborator Workflow)

### Option A: Pure-Python / SQL / Stateful API Benchmark (e.g., `BIRD-SQL`, `tau2-bench`, `BFCL`, `ZebraLogic`)
1. Copy one of the built-in adapters (`rsi_harbor/adapters/bird_sql.py` or `tool_policy.py`) into `rsi_harbor/adapters/<your_domain>.py`.
2. Subclass `BaseBenchmarkAdapter` and implement:
   - `build_starter_seeds()` / `load_external_seeds(source_path, limit)` returning `list[HarborTaskSpec]`
   - `default_operators()` (3–5 domain-authentic structural operators—never length/grind inflation!)
   - `default_difficulty_guidance()`
3. Register your adapter in `rsi_harbor/adapters/__init__.py`.
4. Verify 100% pass on the 7-stage coupled gate:
   ```bash
   .venv/bin/python -m rsi_harbor validate --dataset runs/<your_domain>_g0 --backend local
   ```

### Option B: Existing External Harbor Dataset (e.g., `terminal-bench@2.0`)
Import directly with zero custom Python code:
```bash
.venv/bin/python -m rsi_harbor import-harbor \
  --source /path/to/terminal-bench-tasks \
  --out runs/terminal_g0 \
  --domain terminal_bench \
  --limit 30

.venv/bin/python -m rsi_harbor validate --dataset runs/terminal_g0 --backend harbor-cli --env-type docker
```

---

## 4. The 5 Built-In ICML Experimental Arms

Pass `--arm <name>` to `python -m rsi_harbor run` (identical seed set, ladder, and budget across arms):

| Arm | Playbook | Gate | Purpose |
| :--- | :--- | :--- | :--- |
| `rsi` | Weighted + Outer-Loop Meta-Evolver | 7-stage Coupled Gate | **Full RSI-Bench** |
| `static` | Frozen G0 Playbook | 7-stage Coupled Gate | Ablates Meta-Evolver |
| `naive` | Frozen Playbook | Uncoupled Naive Gate (schema + oracle only) | Quantifies **Goodhart Cascade** |
| `perturbation` | Fixed single operator | 7-stage Coupled Gate | DyVal-style perturbation baseline |
| `best_of_n` | Uniform random operators, no early stop | 7-stage Coupled Gate | Ablates operator weighting vs. brute sampling |

---

## 5. Double-Blind Human Audit & 2PL-IRT Analysis

Export an anonymized mixed review packet across arms (strips arm names & task IDs, writes a separate `sealed_answer_key.json`):
```bash
.venv/bin/python -m rsi_harbor export-audit \
  --arm-dir rsi=runs/exp_rsi/g3_selected \
  --arm-dir naive=runs/exp_naive/g3_selected \
  --out runs/audit_pack \
  --samples-per-arm 20
```

Once two collaborators independently fill in copies of `blind_review_sheet.json`, compute Cohen's $\kappa$ and per-arm Soundness / Flawed / Grind rates:
```bash
.venv/bin/python -m rsi_harbor score-audit \
  --key runs/audit_pack/sealed_answer_key.json \
  --annotator-a runs/audit_pack/annotator_1.json \
  --annotator-b runs/audit_pack/annotator_2.json
```

For joint 2PL-IRT ability calibration ($\theta$), Fisher Test Information Curves $I(\theta)$, Spearman $\rho$, Kendall $\tau$, and paired bootstrap CIs, import directly from `rsi_harbor.psychometrics`.
