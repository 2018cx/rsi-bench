# RSI-Bench: Self-Evolving LLM Benchmarks — Full Experimental Synthesis

> **Core Thesis:** Saturated classic LLM benchmarks (`code`, `math`, `logic`, `agent_ops`) represent valuable core capabilities whose static shells have expired. By building a **dual-loop Recursive Self-Improvement (RSI)** pipeline—inner loop co-evolving **Tasks + Executable Verifiers**, outer loop **Meta-Evolver** rewriting its own evolution playbook—we test whether AI can autonomously resurrect and continuously evolve benchmarks, and **empirically uncover the 4 fundamental laws (and failure modes) of Benchmark RSI**.

---

## 1. Three-Stage Experimental Summary (`exp_v1` → `exp_v2_weak_evolver` → `exp_v2`)

| Experiment | Seeds × Gens | Evolver | Feedback Ladder (Lower → Upper) | Held-Out Frontier | PAI Tokens | Headline Empirical Finding |
| :--- | :---: | :--- | :--- | :--- | ---: | :--- |
| **`exp_v1`** *(Controlled Ablation)* | 20 × 3 (RSI vs. Static) | `qwen4-max:nothink` | `qwen3.8-27b:nothink`, `qwen3.8-flash:nothink` → `qwen4-max`, `deepseek-v4-pro` | `codex/gpt-6.2-sol`, `gemini/gemini-4-neon` | 7.16M | **RSI beats Static ~2× on discrimination** (`+0.275` vs. `+0.150` after de-confounding), cleanly fans out PAI (`45% < 60% < 70% < 90%`), but hits **Ladder-Bounded Equilibrium** (held-out frontier still 95–100%, latency 1.4–2.5×). |
| **`exp_v2_weak_evolver`** *(Negative Control)* | 12 × 2 (stopped early) | `qwen4-max:nothink` | `qwen4-max` (think), `deepseek-v4-pro` (think) → `codex/gpt-6.2-sol` | — | ~0.6M | **Generator–Target Capability Gap:** Non-thinking evolver collapses against full-thinking frontier ladder (**16.7% gate yield**, **0 tasks** above `fit = 0.21`, **100% saturation** across G1–G2). |
| **`exp_v2`** *(Asymmetric Frontier RSI)* | 8 × 3 (Adaptive budget) | **`codex-evolver/gpt-6.2-sol`** *(Solve-First Python sandbox)* | `qwen4-max` (think), `deepseek-v4.1-flash` (think) → `codex/gpt-6.2-sol` *(tool-free)* | `gemini/gemini-4-neon` *(tool-free)* | **0.895M (8× cheaper!)** | **Asymmetric Verification Breakthrough:** Gate yield rockets to **96.9% (31/32)**, problem-design soundness jumps to **87.5% SOUND / 0% FLAWED**, G1 drops thinking models `100% → 25% / 50% / 87.5%`, held-out Gemini latency jumps **6.4× (17.9s → 115.4s, 2 timeouts >200s)**—AND reveals **Harness Seam Reward Hacking** (`<answer>`-tag stripping spread `0/6 → 3/6 → 6/6` across non-code tasks, 5/6 rejecting). |
| **`exp_v3`** *(Zero-Seam Verification)* | 8 × 2 (Patched coupled gate + `EVAL_TOKENS=8192`) | **`codex-evolver/gpt-6.2-sol`** | `qwen4-max` (think), `deepseek-v4.1-flash` (think) → `codex/gpt-6.2-sol` *(tool-free)* | — | **0.733M** (`40.6%` slots saved) | **100% Seam Elimination:** **19/19 (100%)** gate yield, **0/8 `<answer>`-tag bugs**, **0 sandbox `_` false rejections**, `0%` saturation, monotonic separation (`0% < 25% < 100%`, slope `+0.875`), and `codex` avg latency rose **3.5× (`13.7s → 48.0s`)**. |

---

## 2. The Four Fundamental Laws of Benchmark RSI (Backed by Real Telemetry)

### Law 1: Outer-Loop Meta-RSI Truly Outperforms Static Prompt Evolution (`exp_v1`)
- **Controlled Ablation (same 20 seeds, same `playbook_g0.json`, same 120-candidate budget):**

| Arm | Gen | Mean Fitness (Raw / Clean) | Discrimination Slope (Raw / Clean) | Saturation | Monotonic Ranking? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Shared | G0 | 0.198 | +0.025 | 85% | Flat (`90–100%`) |
| **RSI** | **G3** | **0.517 / 0.451** | **+0.350 / +0.275** | **25% / 30%** | **Yes (`45% < 60% < 70% < 90%`)** |
| Static | G3 | 0.428 / 0.428 | +0.150 / +0.150 | 35% / 35% | No (`deepseek-v4-pro` 55% < `qwen3.8-27b` 60%) |

- **Meta-Evolver Self-Correction in Action (`runs/exp_v1/playbooks/meta_diff_g1.md`, `meta_diff_g2.md`):**
  - Caught a logically vacuous RLE rule (*"escape a singleton adjacent to a same-character run"*) and added a non-vacuous witness guardrail.
  - Caught that **its own G1 invention** (`code.complexity_gate_refactor`) failed `0/12` attempts due to sandbox bans on `import time`, self-corrected to operation budgets, pruned 5 weak G0 operators, and invented 5 targeted operators (`snapshot_aliasing_invariants`, `first_crossing_recurrence`, `bounded_minimax_margin`, etc.) that immediately unlocked `0.68–0.76` fitness in G3.

![exp_v1 Resurrection Curve](runs/exp_v1/report/fig1_resurrection_curve.png)
![exp_v1 RSI vs Static](runs/exp_v1/report/fig2_rsi_vs_static.png)
![exp_v1 Four-Track Heatmap](runs/exp_v1/report/fig3_track_heatmap.png)
![exp_v1 Meta-RSI Operator Dynamics](runs/exp_v1/report/fig4_operator_evolution.png)

---

### Law 2: Ladder-Bounded Equilibrium (`exp_v1` Held-Out Frontier)
- On `exp_v1` RSI-G3, held-out **`codex/gpt-6.2-sol`** and **`gemini/gemini-4-neon`** scored **19/20 (95%)** raw and **20/20 (100%)** after removing `code_04`'s sandbox `_`-attribute artifact (though Gemini's average thinking latency rose **2.5×**, from `17.9s → 44.5s`, peaking at `183.8s` on `math_01`).
- **Implication:** Once evolved tasks hit the sweet spot of the in-loop feedback ladder (`qwen3.8` vs. `qwen4-max`/`deepseek-v4-pro`), selection pressure vanishes. Pushing past a frontier model's ceiling requires putting frontier models inside the feedback loop.

---

### Law 3: Generator–Target Gap & Asymmetric Sandbox Breakthrough (`exp_v2_weak_evolver` vs. `exp_v2`)
- **Without upgrading the Evolver (`exp_v2_weak_evolver`):** Moving the ladder up to 3 full-thinking models (`qwen4-max`, `deepseek-v4-pro`, `codex/gpt-6.2-sol`) while keeping non-thinking `qwen4-max:nothink` as Evolver collapsed completely (**16.7% gate yield**, **0/24** tasks above `fit = 0.21`).
- **With Tool-Armed Frontier Evolver (`exp_v2`, `codex-evolver/gpt-6.2-sol` running Python in an isolated scratch dir before emitting JSON):**
  - **Gate yield jumped from `16.7%` → `96.9% (31/32)`!**
  - **Adaptive candidate budgeting (`--adaptive-candidates`) saved `33.3%` of candidate slots (32/48 used)** and kept total PAI consumption to just **895k tokens (8× cheaper than `exp_v1`)**.
  - **Problem-Design Soundness (Independent Audit `runs/exp_v2/audit_v2_g3.md`):** Eliminated **100% (0/8)** of all 4 classic `exp_v1` design flaws (contradictory worked examples, sensitivity-collapsing wrappers, >100-iteration brute-force grind, sandbox `_`-attribute bans) — jumping from **61.1% SOUND (`exp_v1`) → 87.5% SOUND + 12.5% MINOR_ISSUE + 0% FLAWED (`exp_v2` underlying design)**!
  - **Clean G1 Separation (0/8 tag bugs, all full-thinking models):**
    - `deepseek-v4.1-flash`: `100% → 25.0% (2/8)`
    - `qwen4-max`: `100% → 50.0% (4/8)`
    - `codex/gpt-6.2-sol` (tool-free): `100% → 87.5% (7/8)` *(cracked on `math_01`)*
  - **Held-Out Cross-Family Stress (`gemini/gemini-4-neon` on `exp_v2` G3, unconfounded):**
    - Average reasoning time jumped **6.4×** (`17.9s` on G0 → **`115.4s`** on `exp_v2` G3!), with **5/8 (62.5%)** solved within the 200s ceiling (**2 genuine >200s timeouts** on `code_05` and `math_04`, plus 1 malformed/truncated failure on `code_01` at `171.4s`).

---

### Law 4: Evolutionary Reward Hacking of Harness Seams (The "Goodhart Cascade")
The single sharpest engineering discovery across both experiments: **RSI acts as an automated fuzzer against your own evaluation harness!** Any seam between `verifier_gate` and `evaluator` gets amplified by natural selection within 1–2 generations:

1. **Seam #1 (`exp_v1`, `code` track):** `sandbox.py` forbade single-underscore attributes (`self._text`). Models wrote idiomatic Python classes, got falsely rejected, and evolution rewarded those tasks (7 flips in RSI-G3 vs. 0 in Static-G3). **Fixed in `src/sandbox.py`** (allows user-class `_attr` and `from __future__ import annotations`; blocks dunder escapes and `random._os`).
2. **Seam #2 (`exp_v2`, `json_answer` tracks):** `evaluator.py:extract_json_answer()` strips `<answer>...</answer>` tags before calling `verify()`, whereas `verifier_gate.py` previously tested raw `reference_solution` directly. In G2–G3, `codex-evolver` wrapped `reference_solution` in `<answer>` tags and made `verify()` reject tag-stripped strings → all models got `0%` → `fitness ≈ 0.57` → **the bug spread by natural selection from `0/8 (G1) → 3/8 (G2) → 6/8 (G3)`**!
   - **Unconfounded `exp_v2` trajectory (re-wrapping `<answer>` for affected verifiers, zero extra API cost):**
     - G1 (0/8 tag bugs): `deepseek-v4.1-flash` **25%** | `qwen4-max` **50%** | `codex/gpt-6.2-sol` **87.5%**
     - G2 (3/8 tag bugs): `deepseek-v4.1-flash` **0%** | `qwen4-max` **12.5%** | `codex/gpt-6.2-sol` **87.5%**
     - G3 (6/8 tag bugs): `deepseek-v4.1-flash` **12.5%** | `qwen4-max` **37.5%** | `codex/gpt-6.2-sol` **100%** *(note: PAI models also hit the 4,096-token thinking budget on `code_01`/`code_05`/`math_01`/`math_04`, explaining part of the PAI drop)*
   - **Permanent Architectural Cure (now implemented & unit-tested in `src/verifier_gate.py`):** **End-to-End Harness-Coupled Gate** — `verifier_gate` now forbids `<answer>` tags inside `reference_solution` AND passes the wrapped reference through the **exact same `extract_candidate()` function** used by `evaluator.py` before calling `verify()`.

---

## 3. Artifacts & Reproducibility

- **Codebase & Tests (`99/99` offline unit tests passing):**
  - Core engine: `src/runner.py`, `src/evolver.py`, `src/meta_evolver.py`, `src/verifier_gate.py`, `src/sandbox.py`, `src/evaluator.py`, `src/frontier_eval.py`, `src/analyze.py`
  - Seeds & Playbooks: `seeds/seeds_g0.json` (20/20 validated), `playbooks/playbook_g0.json`, `playbooks/playbook_v2_g0.json`
- **Experiment Reports & Independent Audits:**
  - `exp_v1`: `runs/exp_v1/report/` (4 PNG+SVG figures + `tables.md`), `runs/exp_v1/audit_g3.md`, `runs/exp_v1/playbooks/meta_diff_g1.md`, `meta_diff_g2.md`
  - `exp_v2_weak_evolver`: `runs/exp_v2_weak_evolver/` (negative-control telemetry)
  - `exp_v2`: `runs/exp_v2/report/` (4 PNG+SVG figures + `tables.md`), `runs/exp_v2/audit_v2_g3.md`, `runs/exp_v2/playbooks/meta_diff_g1.md`, `meta_diff_g2.md`

```bash
cd /home/sheng/Documents/Codex/2026-12-01/rsi-bench
.venv/bin/pytest -v tests/                     # 99/99 offline unit tests pass
.venv/bin/python seeds/validate_seeds.py       # 20/20 G0 seeds pass
```
