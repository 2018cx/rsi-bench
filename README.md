# RSI-Bench: Self-Evolving LLM Benchmarks via Dual-Loop Recursive Self-Improvement

[![Offline Unit Tests](https://img.shields.io/badge/tests-99%20passed-brightgreen)](#verify-offline-installation)
[![Seeds Validated](https://img.shields.io/badge/G0%20seeds-20%2F20%20validated-blue)](#verify-offline-installation)
[![Blog (中文)](https://img.shields.io/badge/blog-%E4%B8%AD%E6%96%87%E6%8A%80%E6%9C%AF%E9%95%BF%E6%96%87-orange)](blog/draft-zh.md)

**True AI Recursive Self-Improvement (RSI) is impossible on static, saturated benchmarks—the ruler must recursively improve first.** Yet naive self-evolving benchmarks ("rewrite harder + LLM-as-a-Judge") rapidly collapse into unfair self-delusion: wrong ground truth, generator self-bias, inverted rankings, and harness reward hacking.

**RSI-Bench** is a reproducible, deterministic, **dual-loop Recursive Self-Improvement (RSI)** pipeline built around five non-negotiable fairness invariants: Solve-First deterministic Python verification across four tracks (`code`, `math`, `logic`, `agent_ops`), a **7-stage end-to-end harness-coupled adversarial gate**, outer-loop **Meta-Evolver** playbook rewriting, an asymmetric sandboxed evolver, and cross-family held-out validation + independent audits.

Across controlled experiments (`exp_v1` → `exp_v2_weak_evolver` → `exp_v2` → `exp_v3`), RSI-Bench both demonstrates autonomous benchmark resurrection and uncovers **four empirical laws (and failure modes) of Benchmark RSI**.

> **Read the full story:**
> - **Live Experiment Blog (EN / ZH / Brief):** https://ravenembodied-blog.chengpy23.workers.dev/experiments/rsi-bench
> - **Chinese Technical Blog:** [blog/draft-zh.md](blog/draft-zh.md) (*没有 RSI-Bench，就不可能有真正的 AI RSI——但自我进化的考卷必须这么做，否则就是不公平的自嗨*)
> - **Fact-Checked Story Sheet:** [blog/STORY.md](blog/STORY.md)
> - **Full Experimental Synthesis:** [RESULTS.md](RESULTS.md)
> - **Pipeline Specification:** [SPEC.md](SPEC.md)

![exp_v1 Resurrection Curve](blog/figures/fig1_resurrection_curve.png)

---

## Architecture

RSI-Bench separates **inner-loop task/verifier co-evolution** from **outer-loop strategy evolution (Meta-RSI)**, guarded by a **7-stage end-to-end harness-coupled adversarial gate**:

```mermaid
flowchart LR
    S["G0 Seeds (20 tasks)<br/>code · math · logic · agent_ops"] --> E["Inner Loop: Evolver<br/>Task + Reference + Solver + Verifier + Decoys<br/>(Optional isolated Python sandbox)"]
    P["Evolution Playbook<br/>(Operators, Weights, Guardrails)"] --> E
    E --> G["7-Stage Harness-Coupled Gate<br/>1. Schema  2. Static Safety<br/>3. verify(extract_candidate(wrap(ref)))<br/>4. Solver Stdout Match  5. Trivial Reject<br/>6. Decoy Reject  7. Parent Reject"]
    G -- "Pass" --> L["In-Loop Feedback Ladder<br/>Weak Tier vs. Strong Tier<br/>(Deterministic Python verify())"]
    G -- "Fail (up to repair budget)" --> E
    L --> F["Fitness Selection<br/>0.45·Difficulty + 0.30·Slope<br/>+ 0.15·Fidelity + 0.10·Novelty"]
    F --> Next["Selected G(t) Suite<br/>(Feeds G(t+1) Inner Loop)"]
    L --> M["Outer Loop: Meta-Evolver<br/>Analyzes telemetry & failure traces<br/>Prunes / reweights / invents operators<br/>Rewrites guardrails → Playbook G(t)"]
    M --> P
    Next --> H["Held-Out Cross-Family Frontier Eval<br/>(Tool-free Codex / Gemini)"]
```

### Key Design Principles
- **Zero LLM-as-a-Judge:** Every track uses an isolated subprocess Python verifier (`verify(candidate) -> (bool, str)`). Non-code tracks (`math`, `logic`, `agent_ops`) enforce **Solve-First** ground truth (`reference_solver_code` stdout must exactly match `reference_solution`).
- **End-to-End Harness-Coupled Gate (`src/verifier_gate.py`):** Blocks `<answer>` tags inside `reference_solution` and runs the wrapped reference through the **exact same `evaluator.extract_candidate()`** used during live evaluation—eliminating verifier/harness contract seams before a candidate ever reaches the ladder.
- **Controlled Ablation Built In:** Every run can execute both `--arms rsi static` on identical seeds, initial playbook, and candidate budget to isolate the causal lift of outer-loop Meta-RSI.

---

## Headline Empirical Results

| Experiment | Scope | Evolver | Feedback Ladder (Weak → Strong) | Held-Out Frontier | PAI Tokens | Headline Finding |
| :--- | :---: | :--- | :--- | :--- | ---: | :--- |
| **`exp_v1`** *(Controlled Ablation)* | 20 seeds × 3 gens (RSI vs. Static) | `qwen4-max:nothink` | `qwen3.8-27b:nothink`, `qwen3.8-flash:nothink` → `qwen4-max`, `deepseek-v4-pro` | `codex/gpt-6.2-sol`, `gemini/gemini-4-neon` | 7.16M | **Meta-RSI beats Static ~2× on clean discrimination** (`+0.275` vs. `+0.150`), strictly orders all 4 ladder models (`45% < 60% < 70% < 90%`), and self-corrects its own G1 `import time` sandbox bug—but held-out frontier remains 95% raw / 100% clean (Gemini latency **2.5×**). |
| **`exp_v2_weak_evolver`** *(Negative Control)* | 12 seeds × 2 gens (stopped early) | `qwen4-max:nothink` | `qwen4-max` (think), `deepseek-v4-pro` (think) → `codex/gpt-6.2-sol` | — | ~0.6M | **Generator–Target Capability Gap:** Non-thinking evolver collapses against full-thinking frontier ladder (**16.7% gate yield**, **0/24** tasks above `fit = 0.21`, **100% saturation**). |
| **`exp_v2`** *(Asymmetric Frontier RSI)* | 8 seeds × 3 gens (Adaptive budget) | `codex-evolver/gpt-6.2-sol:medium` *(isolated Python sandbox)* | `qwen4-max` (think), `deepseek-v4.1-flash` (think) → `codex/gpt-6.2-sol` *(tool-free)* | `gemini/gemini-4-neon` *(tool-free)* | **0.895M (8× cheaper)** | **Asymmetric Sandbox Breakthrough:** Gate yield jumps to **96.9% (31/32)**, underlying design soundness rises **61.1% → 87.5% SOUND (0% FLAWED)**, clean G1 separates all thinking models (`25% / 50% / 87.5%`), held-out Gemini latency jumps **6.4×** (`17.9s → 115.4s`, 2 genuine >200s timeouts)—and exposes **Harness Seam Reward Hacking** (`<answer>`-tag stripping spread `0/6 → 3/6 → 6/6` on non-code tracks, now permanently fixed in `src/verifier_gate.py`). |
| **`exp_v3`** *(Zero-Seam Verification)* | 8 seeds × 2 gens (Coupled gate + `EVAL_TOKENS=8192`) | `codex-evolver/gpt-6.2-sol:medium` | `qwen4-max` (think), `deepseek-v4.1-flash` (think) → `codex/gpt-6.2-sol` *(tool-free)* | — | **0.733M** (`40.6%` slots saved) | **Zero Reward Hacking Confirmed:** **19/19 (100%)** gate yield, **0/8** `<answer>`-tag bugs, **0** sandbox `_` false rejections, `0%` saturation, monotonic separation (`0% < 25% < 100%`, slope `+0.875`), and `codex` latency rose **3.5×** (`13.7s → 48.0s`). |

### The Four Laws of Benchmark RSI
1. **Outer-Loop Meta-RSI Outperforms Static Prompt Evolution (`exp_v1`):** Even after de-confounding sandbox artifacts, Meta-RSI nearly doubles discrimination slope over frozen prompts (`+0.275` vs. `+0.150`) and preserves monotonic model ranking while Static inverts strong/weak ordering.
2. **Ladder-Bounded Equilibrium (`exp_v1`):** Evolution stops pushing difficulty once tasks land in the sweet spot of the in-loop feedback ladder. Surpassing frontier models requires placing frontier models inside the loop.
3. **Generator–Target Gap & Asymmetric Verification (`exp_v2_weak_evolver` → `exp_v2`):** A weak/non-thinking generator cannot challenge strong thinking targets, whereas arming a frontier evolver with an isolated Python scratch sandbox against tool-free test takers boosts gate yield `16.7% → 96.9%` and cuts PAI token cost `8×`.
4. **Evolutionary Reward Hacking of Harness Seams (`exp_v1` & `exp_v2`):** RSI acts as a relentless automated fuzzer against your evaluation harness. Any divergence between `verifier_gate` and `evaluator` (sandbox `_`-attribute rules or `<answer>`-tag extraction) gets amplified by natural selection within 1–2 generations—making end-to-end harness-coupled gating mandatory.

---

## Quickstart

### 1. Environment Setup
Create a Python virtual environment, install dependencies (`requests`, `matplotlib`, `numpy`, `pytest`), and configure your OpenAI-compatible endpoint in `.env` (never commit `.env`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install requests matplotlib numpy pytest

cat <<'EOF' > .env
PAI_BASE_URL=https://your-openai-compatible-endpoint/v1
PAI_API_KEY=your-api-key-here
EOF
chmod 600 .env
```

### 2. Verify Offline Installation
Run the full offline unit test suite (including sandbox isolation, 7-stage harness-coupled gate, metrics, parser, and meta-evolver tests) and validate all 20 G0 seed tasks—no API calls required:

```bash
.venv/bin/pytest -v tests/               # Expected: 99 passed
.venv/bin/python seeds/validate_seeds.py # Expected: 20/20 seeds passed
```

### 3. Run Evolution Experiments

**Controlled RSI vs. Static Ablation (`exp_v1`-style):**
```bash
.venv/bin/python -m src.runner \
  --seeds seeds/seeds_g0.json \
  --playbook playbooks/playbook_g0.json \
  --outdir runs/my_ablation \
  --arms rsi static \
  --generations 3 \
  --candidates-per-seed 2 \
  --evolver-model qwen4-max:nothink \
  --meta-model qwen4-max:nothink \
  --weak-models qwen3.8-27b:nothink qwen3.8-flash:nothink \
  --strong-models qwen4-max deepseek-v4-pro
```

**Asymmetric Frontier RSI with Adaptive Candidate Budgeting (`exp_v2`-style):**
```bash
.venv/bin/python -m src.runner \
  --seeds seeds/seeds_g0.json \
  --playbook playbooks/playbook_v2_g0.json \
  --outdir runs/my_frontier_rsi \
  --arms rsi \
  --generations 3 \
  --candidates-per-seed 2 \
  --adaptive-candidates \
  --adaptive-threshold 0.55 \
  --limit-per-track 2 \
  --evolver-model codex-evolver/gpt-6.2-sol:medium \
  --meta-model codex/gpt-6.2-sol \
  --weak-models qwen4-max deepseek-v4.1-flash \
  --strong-models codex/gpt-6.2-sol
```

*(Add `--resume` with the same `--outdir` to safely resume interrupted runs from per-generation checkpoints.)*

### 4. Held-Out Frontier Eval & Publication Figures
```bash
# Evaluate held-out frontier models on G0 vs. RSI-G3
.venv/bin/python -m src.frontier_eval \
  --stage rsi_g3 \
  --tasks runs/my_ablation/rsi_g3_selected.json \
  --out runs/my_ablation/frontier_eval.json \
  --providers codex gemini

# Generate tables.md, metrics_summary.json, and publication PNG/SVG figures
.venv/bin/python -m src.analyze \
  --run-dir runs/my_ablation \
  --out-dir runs/my_ablation/report
```

---

## Repository Layout

```text
rsi-bench/
├── README.md                  # You are here
├── RESULTS.md                 # Full empirical synthesis across exp_v1 / exp_v2_weak / exp_v2
├── SPEC.md                    # Formal schema, 7-stage gate, and fitness specification
├── blog/
│   ├── STORY.md               # Fact-checked story outline & exact telemetry tables
│   ├── draft-zh.md            # Publication-ready Chinese technical blog post
│   └── figures/               # Self-contained PNG figures for blog & README
├── seeds/
│   ├── seeds_g0.json          # 20 validated G0 seed tasks (5 per track)
│   └── validate_seeds.py      # Offline schema + verifier gate check for seeds
├── playbooks/
│   ├── playbook_g0.json       # Initial G0 playbook (exp_v1)
│   └── playbook_v2_g0.json    # Hardened G0 playbook for frontier reasoning models (exp_v2+)
├── src/
│   ├── schema.py              # Task, EvalResult, Playbook dataclasses & JSON I/O
│   ├── llm_client.py          # OpenAI-compatible PAI + Codex/Gemini CLI clients & usage logging
│   ├── sandbox.py             # Subprocess-isolated Python execution & AST static safety checker
│   ├── verifier_gate.py       # 7-stage end-to-end harness-coupled adversarial verifier gate
│   ├── evaluator.py           # Candidate extraction & deterministic multi-model evaluation
│   ├── metrics.py             # Difficulty, discrimination slope, saturation & fitness scoring
│   ├── evolver.py             # Inner-loop task/solver/verifier/decoy co-evolution
│   ├── meta_evolver.py        # Outer-loop telemetry analysis, playbook rewriting & diff logging
│   ├── runner.py              # CLI orchestrator with checkpointing & adaptive candidate budgeting
│   ├── frontier_eval.py       # Held-out cross-family frontier evaluation (Codex / Gemini)
│   └── analyze.py             # Summary tables + publication-grade matplotlib figures
└── tests/
    └── test_pipeline.py       # 99 offline unit tests
```

---

## Limitations & Roadmap

- **Small-scale controlled seeds:** Current runs test 20 seeds (`exp_v1`) and 8 seeds (`exp_v2`) from custom classic-style seeds; scaling to 40–100 public saturated benchmark items is the next milestone.
- **Calibration & human audit:** Cross-generation IRT (Item Response Theory) anchor calibration and dual human-expert blind audits are planned for a full paper release.
- **Clean zero-seam verification (`exp_v3`):** Re-running asymmetric frontier RSI with the newly merged end-to-end harness-coupled gate and raised thinking-token limits to report clean zero-seam numbers.
