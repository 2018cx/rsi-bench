# SQL Meta-RSI results

## Selected suites

| Arm | Stage | Qwen | DeepSeek | Codex (held out) | Ladder gap | Both ladder models pass | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| adaptive | G0 | 2/12 | 4/12 | 9/12 | +16.7 pp | 17% | – |
| adaptive | G1 | 3/12 | 4/12 | 8/12 | +8.3 pp | 25% | 19/24 |
| adaptive | G2 | 4/12 | 4/12 | 10/12 | +0.0 pp | 33% | 20/24 |
| adaptive | G3 | 3/12 | 3/12 | 7/12 | +0.0 pp | 25% | 20/24 |
| frozen | G0 | 2/12 | 4/12 | 9/12 | +16.7 pp | 17% | – |
| frozen | G1 | 3/12 | 4/12 | 8/12 | +8.3 pp | 25% | 19/24 |
| frozen | G2 | 4/12 | 4/12 | 9/12 | +0.0 pp | 33% | 18/24 |
| frozen | G3 | 3/12 | 3/12 | 7/12 | +0.0 pp | 25% | 20/24 |

## Paired G3 comparison

Each seed lineage contributes one paired observation. The arms share the exact task variant on 9/12 lineages. The 95% cluster-bootstrap intervals resample four databases and are descriptive. An interval of [0, 0] reflects identical observed per-lineage outcomes. Equivalence beyond this cohort requires additional data.

| Model | Adaptive only | Frozen only | Adaptive − frozen | 95% interval |
|---|---:|---:|---:|---:|
| Qwen | 0 | 0 | +0.0 pp | [+0.0, +0.0] pp |
| DeepSeek | 0 | 0 | +0.0 pp | [+0.0, +0.0] pp |
| Codex (held out) | 0 | 0 | +0.0 pp | [+0.0, +0.0] pp |

## Adaptive playbook decisions

- After G1, weights {'rename': 3, 'distractor': 1, 'combined': 2}, both rename scope, up to 1 columns, 55% distractor retention, sample style. Rename is the only operator with positive separation (1 vs 0) and high gate yield (7/7); increase its weight to 3. Distractor has zero separation and heavy gate rejects (12 'no meaningful wrong answer'), so keep weight 1 and decoy_keep 55 to avoid degenerate distractors. Combined shows no separation and gate rejects from both distractor and rename errors; modestly raise to 2 to exploit rename component while limiting distractor exposure. Keep rename_scope both, rename_columns 1, and distractor_style sample as evidence is weak to change.
- After G2, weights {'rename': 3, 'distractor': 1, 'combined': 2}, both rename scope, up to 1 columns, 55% distractor retention, sample style. Telemetry shows no operator separates DeepSeek from Qwen in the intended direction (all separates_in_intended_direction=0, inverse_separation=0), so evidence for reweighting is weak; keep weights unchanged. Rename has the highest gate yield (9/9) and chosen rate (5/9) with only 1 binding-related reject, so retain rename_scope=both and rename_columns=1. Distractor and combined suffer heavy gate rejects from 'distractor did not produce a meaningful wrong answer' (8 and 19), indicating decoy quality is the bottleneck; lowering decoy_keep would shrink the synthetic table and risk degenerate distractors, so keep decoy_keep=55 and distractor_style=sample. No change is supported by aggregate outcomes.

## Inference accounting

| Model | Unique responses | Transport attempts |
|---|---:|---:|
| Qwen | 76 | 76 |
| DeepSeek | 76 | 76 |
| Codex (held out) | 47 | 47 |
