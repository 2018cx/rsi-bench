# SQL Meta-RSI results

## Selected suites

| Arm | Stage | Qwen | DeepSeek | Codex (held out) | Ladder gap | Both ladder models pass | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| adaptive | G0 | 12/12 | 12/12 | 12/12 | +0.0 pp | 100% | – |
| adaptive | G1 | 11/12 | 12/12 | 12/12 | +8.3 pp | 92% | 24/24 |
| adaptive | G2 | 12/12 | 11/12 | 12/12 | -8.3 pp | 92% | 24/24 |
| adaptive | G3 | 12/12 | 12/12 | 12/12 | +0.0 pp | 100% | 24/24 |
| frozen | G0 | 12/12 | 12/12 | 12/12 | +0.0 pp | 100% | – |
| frozen | G1 | 11/12 | 12/12 | 12/12 | +8.3 pp | 92% | 24/24 |
| frozen | G2 | 11/12 | 11/12 | 12/12 | +0.0 pp | 83% | 24/24 |
| frozen | G3 | 11/12 | 12/12 | 12/12 | +8.3 pp | 92% | 24/24 |

## Paired G3 comparison

Each seed lineage contributes one paired observation. The arms share the exact task variant on 8/12 lineages. The 95% cluster-bootstrap intervals resample four databases and are descriptive. An interval of [0, 0] reflects identical observed per-lineage outcomes. Equivalence beyond this cohort requires additional data.

| Model | Adaptive only | Frozen only | Adaptive − frozen | 95% interval |
|---|---:|---:|---:|---:|
| Qwen | 1 | 0 | +8.3 pp | [+0.0, +25.0] pp |
| DeepSeek | 0 | 0 | +0.0 pp | [+0.0, +0.0] pp |
| Codex (held out) | 0 | 0 | +0.0 pp | [+0.0, +0.0] pp |

## Adaptive playbook decisions

- After G1, weights {'rename': 1, 'distractor': 1, 'combined': 3}, both rename scope, up to 1 columns, 55% distractor retention, sample style. Only combined shows any separation (1 intended-direction, 0 inverse) and a Qwen format failure, while rename and distractor have zero separation across all slots. Increase combined weight to 3 to emphasize the only operator with observed discriminative signal; keep rename and distractor at 1 since evidence is weak. Keep rename_scope, rename_columns, decoy_keep, and distractor_style unchanged because no telemetry supports altering them and lower decoy_keep risks degenerate distractors.
- After G2, weights {'rename': 2, 'distractor': 1, 'combined': 3}, both rename scope, up to 1 columns, 55% distractor retention, sample style. Rename is the only operator with any DeepSeek failure (1 column_binding) and shows inverse separation (1), while distractor and combined show zero separation and zero DeepSeek failures. Increasing rename weight from 1 to 2 is supported by rename's non-zero diagnostic signal and its higher chosen rate (4/9) relative to combined (3/10); distractor stays at 1 because it produced no separation and no DeepSeek failures. Combined stays at 3 because it is the highest-yield operator (10/10 gate, 10/10 both models) and no evidence supports reducing it. rename_scope, rename_columns, decoy_keep, and distractor_style are unchanged because telemetry provides no aggregate evidence to justify altering them; lowering decoy_keep risks degenerate distractors without observed benefit.

## Inference accounting

| Model | Unique responses | Transport attempts |
|---|---:|---:|
| Qwen | 100 | 100 |
| DeepSeek | 100 | 100 |
| Codex (held out) | 56 | 62 |
