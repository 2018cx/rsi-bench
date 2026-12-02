# SQL Meta-RSI on BIRD Mini-Dev

This experiment carries the [SQLite scoring pilot](../sql_pilot/README.md) through the inner and outer loops of RSI-Bench. It starts with 12 fixed questions from four databases. Each lineage keeps its question and evolves its schema over three generations. The analysis follows the adaptive-versus-static design in [SPEC.md](../../SPEC.md) with a SQLite-specific generator and verifier.

![SQL Meta-RSI comparison](results/sql_meta_rsi.png)

See [measured results](results/results.md), [per-lineage outcomes and playbook receipts](results/results.json), and the [vector figure](results/sql_meta_rsi.pdf). The shaded G0/G1 stages share prompts and responses. The arms first diverge at G2. Qwen and DeepSeek drive selection, so their gap is an in-loop measure. Codex is held out of candidate evaluation, selection, and playbook rewriting. Gate yield is the share of candidate slots filled after bounded retries.

The first rewrite changed the rename, distractor, and combined weights from 1:1:1 to 3:1:2. The second rewrite retained those settings. Gate yield was 20/24 versus 18/24 at G2 and 20/24 in both arms at G3. At G3, the arms shared the same task variant on 9 of 12 lineages and every model had identical paired outcomes, including on the three distinct variants. Codex passed 7 of 12 in each arm, compared with 9 of 12 at G0. The Qwen–DeepSeek ladder gap fell to zero in both arms.

## Inner loop

- **Rename** applies SQLite table and column renames to reference dependencies. SQLite itself rewrites the reference query through a temporary fixture view and updates matching foreign-key declarations.
- **Distractor** adds a similarly named sample, forecast, or staging table with a deterministic sample of rows. The schema presented to the solver describes its scope. **Combined** applies both actions in a single descendant.
- Each slot gets up to six attempts with its preassigned operator. The gate requires reference answers to be informative, stable, and unchanged from the parent on both snapshots. A rename must break the stale reference. An added distractor must admit an executable wrong-table query that returns a nondegenerate wrong answer on at least one snapshot. All model answers use the same bounded read-only SQL executor and must pass both snapshots.
- Both arms use the repository's fitness function with deterministic fidelity of 1 and wording novelty of 0. One accepted candidate is selected per lineage. Ties prefer the earlier slot. A parent survives if both slots exhaust their attempts.

## Outer loop and controls

| Phase | Adaptive arm | Frozen arm |
|---|---|---|
| G0 | Shared seeds and feedback | Shared seeds and feedback |
| G1 | Shared P0 candidate generation and selection | Shared P0 candidate generation and selection |
| G2 | Use the playbook proposed from G1 telemetry | Generate with P0 |
| G3 | Use the playbook proposed from adaptive G2 telemetry | Generate with P0 |

DeepSeek reads aggregate operator yields, gate rejections, per-model outcome counts, and counts of correctly and inversely separating candidates. It returns a validated JSON playbook with three operator weights, rename scope and width, distractor source type and row retention, and a rationale. G1's shared rewrite is logged for both arms. A second frozen-arm rewrite is generated from its own G2 telemetry and discarded. Budgets and evaluation rules stay fixed. Each arm has two candidate slots per lineage per generation, the same six-attempt cap, matched random streams, and the same models per valid candidate. Exact prompts with the same task ID are evaluated once. Model call counts can differ between arms through gate yields and overlap.

**Profiles.** The ladder uses Qwen3.8-Flash-Next with thinking disabled and DeepSeek V4.1 Flash 1017 H20 with reasoning effort `none`, both at temperature 0. The held-out model is Codex `gpt-6.2-sol` at `medium` through the tool-disabled CLI. Both arms use the same model configuration at each stage.

**Scoring.** Use the pilot's BIRD release and frozen task IDs. For each seed, take the original database and the first informative alteration with a different reference result, or the first informative alteration if none differs. This pair is fixed before G0 inference. Use row multisets except where output order is required. BIRD questions 266 and 338 have reference orderings but don't request ordered output, so those two use a multiset.

**Scope.** A single 12-lineage run on four databases estimates the behavior of this specific operator library and set of seeds. Retained task intent and data answer semantics let the experiment target schema grounding. DeepSeek's and Qwen's results include selection effects. Codex is the only held-out model. The G3 comparisons are paired by seed and the four-database bootstrap intervals are descriptive.

## Reproduce

Use Python 3.11+ with the SQLite serialization API enabled. Prepare the [pilot inputs](../sql_pilot/README.md) first. Use the appropriate authenticated provider endpoints.

```bash
export SQL_RSI_DEEPSEEK_URL=https://your-deepseek-endpoint/v1/chat/completions
export SQL_RSI_QWEN_URL=https://your-qwen-endpoint/v1/chat/completions
# Supply SQL_RSI_API_KEY in the environment or use --key-stdin.
python -m experiments.sql_meta_rsi.run run /path/to/run --data /path/to/pilot
```

The runner checkpoints prompts, proposals, valid descendants, model responses, selected tasks, and each playbook rewrite. Re-run the same command to resume. Large SQLite copies and full model responses stay in the run directory.

On a host with an authenticated Codex CLI, the SSH bridge takes new selected prompts from the run directory and sends completions back for scoring. It can start after the runner writes G0 or process the completed run.

```bash
python -m experiments.sql_meta_rsi.heldout --host user@server --port 22 \
  --identity /path/to/key --repo /path/to/repo --run /path/to/run

# On the host that stores the run. Verify all stored SQL answers by re-executing them.
python -m experiments.sql_meta_rsi.report --run-dir /path/to/run --verify --output /path/to/report

# Regenerate figures from committed aggregate results, without API calls or SQLite files.
python -m experiments.sql_meta_rsi.report --summary experiments/sql_meta_rsi/results/results.json \
  --output /path/to/figures
```
