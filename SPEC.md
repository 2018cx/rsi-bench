# RSI-Bench: Self-Evolving LLM Benchmark Pipeline Specification

## 1. Goal
Build a clean, reproducible, low-cost **Recursive Self-Improvement (RSI) for Benchmarks** pipeline that takes saturated classic-style benchmarks across **4 diverse tracks** (`code`, `math`, `logic`, `agent_ops`) and evolves them over multiple generations ($G_0 \to G_3$) with:
1. **Inner Loop (Task + Executable Verifier Co-Evolution)**: Uses multi-model rollout feedback to evolve tasks and deterministic Python verifiers, gated by an adversarial verifier check ("Who Verifies the Verifier?").
2. **Outer Loop (Meta-RSI)**: After each generation, a Meta-Evolver analyzes telemetry (operator yield, model pass/fail traces, discrimination, gate rejections) and rewrites the **Evolution Playbook** (pruning weak operators, mutating existing ones, inventing new operators & verifier guardrails).
3. **Controlled Ablation**: Compare **RSI arm** (Playbook evolves $P_0 \to P_1 \to P_2$) vs **Static arm** (Playbook frozen at $P_0$) on the exact same seeds, models, and budget.
4. **Cross-Family Frontier Transfer**: Evolve using a cheap 4-model PAI ladder (`qwen` + `deepseek`), then evaluate held-out frontier models (`Codex / gpt-6.2-sol` and `Gemini / gemini-4-neon`) on $G_0$ vs RSI-$G_3$.

---

## 2. Directory Layout (`/home/sheng/Documents/Codex/2026-12-01/rsi-bench`)

```text
rsi-bench/
├── SPEC.md
├── .env                     # PAI_BASE_URL, PAI_API_KEY (gitignored, chmod 600)
├── .gitignore
├── seeds/
│   ├── seeds_g0.json        # 20 validated G0 seed tasks (5 per track)
│   └── validate_seeds.py    # Runs verifier_gate + schema checks on seeds_g0.json
├── playbooks/
│   └── playbook_g0.json     # Initial G0 Evolution Playbook across 4 tracks
├── src/
│   ├── __init__.py
│   ├── schema.py            # Dataclasses & JSON serialization for Task, EvalResult, Playbook
│   ├── llm_client.py        # OpenAI-compatible PAI client with retries, concurrency, token/cost logging
│   ├── sandbox.py           # Subprocess-isolated Python execution with timeout & static safety check
│   ├── verifier_gate.py     # Adversarial verifier validation (ref pass, solver match, decoy rejection, parent rejection)
│   ├── evaluator.py         # Runs model ladder on tasks, extracts answers/code, executes verify()
│   ├── metrics.py           # Fitness, difficulty, discrimination slope, novelty, saturation metrics
│   ├── evolver.py           # Inner loop: task + reference + solver + verifier + decoys co-evolution
│   ├── meta_evolver.py      # Outer loop RSI: telemetry analyzer + Playbook self-rewriter + diff logger
│   ├── runner.py            # CLI orchestrator for G0, RSI arm, Static arm, checkpoint/resume
│   └── analyze.py           # Summary tables + publication-grade figures (matplotlib)
├── tests/
│   └── test_pipeline.py     # Unit tests for sandbox, verifier_gate, metrics, schema, parser
└── runs/                    # Timestamped experiment outputs (gitignored or selective)
```

---

## 3. Unified Task Schema

Every task JSON object MUST contain:
```json
{
  "task_id": "code_01_g0",
  "seed_id": "code_01",
  "track": "code",
  "generation": 0,
  "arm": "seed",
  "parent_id": null,
  "operator_used": "seed",
  "capability_tag": "short_snake_case_capability_name",
  "capability_invariants": [
    "Core capability constraint 1",
    "Core capability constraint 2"
  ],
  "prompt": "Self-contained prompt shown to evaluated models...",
  "response_format": "python_code",
  "reference_solution": "...",
  "reference_solver_code": "...",
  "verifier_code": "def verify(candidate: str) -> tuple[bool, str]:\n    ...",
  "decoy_wrong_answers": ["wrong_1", "wrong_2"]
}
```

### Track & Format Rules
- **`track`**: one of `"code"`, `"math"`, `"logic"`, `"agent_ops"`.
- **`response_format`**:
  - `"python_code"` (for `code` track): Prompt instructs model to output a single self-contained Python code block defining the requested function(s). `reference_solution` is valid Python code. `verify(candidate)` runs the candidate code and tests it deterministically.
  - `"json_answer"` (for `math`, `logic`, `agent_ops` tracks): Prompt instructs model to place the final exact answer inside `<answer>...</answer>` tags (integer, canonical fraction string like `"3/7"`, or valid JSON object/list/string). `reference_solution` is the exact string that goes inside `<answer>...</answer>`.
- **`reference_solver_code`**:
  - Optional (`""`) for `code` track (where `reference_solution` IS the code).
  - **REQUIRED** for `math`, `logic`, and `agent_ops` tracks: a self-contained deterministic Python script that prints the exact `reference_solution` to stdout (Solve-First ground-truth guarantee!).
- **`verifier_code`**:
  - Must define `def verify(candidate: str) -> tuple[bool, str]:` using only Python standard library (`math`, `fractions`, `json`, `re`, `itertools`, `collections`, `heapq`, `bisect`, `functools`, `decimal`, `random`, `typing`, `ast`, `copy`, `statistics`, `datetime`).
  - Must NEVER use `os`, `sys`, `subprocess`, `socket`, `urllib`, `http`, `shutil`, `pathlib`, `open`, `eval` on untrusted network/files (NOTE: `code` track verifiers may use `exec(candidate, ns)` inside the isolated sandbox subprocess).
  - Must return `(True, "ok")` on valid solution and `(False, "<reason>")` on invalid solution.
- **`decoy_wrong_answers`**:
  - List of at least 2 plausible WRONG answers/implementations (e.g. off-by-one, naive heuristic, missing edge case). `verify(decoy)` MUST return `False` for every decoy!

---

## 4. Verifier Adversarial Gate (`verifier_gate.py`)

A task passes the gate ONLY IF all checks pass:
1. Required schema fields present & non-empty; `len(decoy_wrong_answers) >= 2`.
2. Static safety check passes on `verifier_code` (and `reference_solver_code` if non-empty).
3. `verify(reference_solution)` returns `(True, ...)` within timeout (5s).
4. If `reference_solver_code` is non-empty (`math`, `logic`, `agent_ops`), running `reference_solver_code` in sandbox succeeds within 5s, and `verify(stdout.strip())` returns `(True, ...)`.
5. Trivial-rejection check: `verify("")`, `verify("0")`, `verify("{}")`, `verify("pass")` ALL return `False`.
6. Decoy-rejection check: Every `decoy` in `decoy_wrong_answers` returns `False`.
7. Parent-rejection check (when `generation >= 1` and `parent_reference_solution` is provided): `verify(parent_reference_solution)` returns `False` (guarantees old solution no longer works).

---

## 5. Model Ladder & Metrics

### Inner-Loop PAI Model Ladder (4 models, ordered weak -> strong)
- Weak/Fast tier: `qwen3.8-27b`, `qwen3.5-flash` (or `deepseek-v4.1-flash`) — configurable via CLI/config.
  Default 4-model ladder:
  - Tier `"weak"`: `qwen3.8-27b`, `qwen3.5-flash`
  - Tier `"strong"`: `qwen4-max`, `deepseek-v4-pro`
- Evolver & Meta-Evolver model: `qwen4-max` (or `deepseek-v4-pro`, configurable).

### Fitness Scoring (`metrics.py`)
Given pass booleans for weak-tier (`p_weak`) and strong-tier (`p_strong`), plus `fidelity` (0..1) and `novelty` (0..1):
- **Difficulty score** `D`:
  - If `p_strong == 1.0 and p_weak == 1.0`: `0.0` (completely saturated!)
  - If `p_strong == 1.0 and p_weak < 1.0`: `0.45` (strong saturated, still separates weak)
  - If `0.25 <= p_strong <= 0.75`: `1.0` (frontier sweet spot!)
  - If `0.0 < p_strong < 0.25`: `0.85` (very hard, solvable)
  - If `p_strong == 0.0 and p_weak == 0.0`: `0.65` (beyond PAI ladder—valuable for frontier transfer, slightly below sweet spot to prevent impossible/over-complicated drift)
  - Otherwise (`p_strong > 0.75 and p_strong < 1.0`): `0.65`
- **Discrimination score** `S`:
  - `slope = p_strong - p_weak`
  - If `slope > 0`: `min(1.0, slope / 0.75)`
  - If `slope == 0 and 0.0 < p_strong < 1.0`: `0.4` (partial discrimination within tiers)
  - If `slope == 0 and p_strong == 0.0`: `0.3`
  - If `slope < 0`: `max(0.0, 0.2 + slope)` (penalize inverted/noisy tasks where weak beats strong!)
- **Combined fitness**:
  `fitness = 0.45 * D + 0.30 * S + 0.15 * fidelity + 0.10 * novelty`
  If `slope < -0.25`, multiply by `0.5` (anti-noise penalty).

---

## 6. Playbook Schema (`playbooks/playbook_g0.json`)

```json
{
  "version": 0,
  "parent_version": null,
  "global_guardrails": [
    "Every evolved task must be 100% self-contained with zero ambiguity.",
    "Never increase difficulty merely by adding verbose prose or misleading wording.",
    "Always generate reference_solver_code first (Solve-First) for math/logic/agent_ops before writing the final answer.",
    "Write thorough verifier tests including edge cases so naive or parent solutions fail."
  ],
  "tracks": {
    "code": {
      "operators": [
        {
          "name": "constraint_shift",
          "weight": 1.0,
          "description": "...",
          "instructions": "...",
          "verifier_pattern": "..."
        }
      ],
      "difficulty_guidance": "..."
    }
  },
  "changelog": "Initial hand-crafted G0 playbook."
}
```
