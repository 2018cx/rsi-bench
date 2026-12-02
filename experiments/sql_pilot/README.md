# SQLite text-to-SQL measurement pilot

This pilot asks how often the same generated SQL passes on the original BIRD SQLite database and on three additional snapshots. It exercises one scoring component for a future SQL track. It does not evolve prompts or compare Meta-RSI with a static playbook.

![Execution scores and per-question outcomes](results/sql_pilot.png)

## Results

| Model and inference profile | Original set EX | Original strict | All snapshots | Filtered suite | Model errors |
|---|---:|---:|---:|---:|---:|
| Codex `gpt-6.2-sol`, medium effort | 10/12 | 9/12 | 8/12 | 9/12 | 0 |
| DeepSeek `deepseek-v4.1-flash-1017-h20`, reasoning off | 4/12 | 4/12 | 4/12 | 4/12 | 0 |
| Qwen `Qwen3.8-Flash-Next`, thinking off | 3/12 | 3/12 | 3/12 | 3/12 | 0 |

On question 240, the Codex query and reference agree on the original and two variants. On the third, a required race result is missing. The reference returns one NULL row, while the generated query returns zero rows. After seeing this case, we added a sensitivity analysis that excludes variants whose reference returns zero rows or only NULL values. It excludes two of 36 variant–question pairs and leaves at least two variants for every question. Under this filter, none of the 16 original strict passes across the three models changes outcome.

On question 338, the Codex query returns the same 35 rows in a different order. The question does not explicitly request ordering, but the reference includes `ORDER BY`. The different result under the set-based and strict comparisons illustrates why an explicit task-level ordering contract is useful.

These are single-attempt results for different inference profiles on a small sample. The preliminary Codex batch was rejected by the adapter because it misclassified a CLI startup diagnostic as a tool action. The table uses the complete rerun after fixing this parser, with the sample and prompts held fixed. The regression test covers that distinction.

The [frozen selection](results/selection.jsonl), [per-question scores](results/scores.jsonl), [snapshot changes](results/variant_changes.json), and [run receipt](results/run_receipt.json) accompany the figure.

## Protocol

- **Source:** BIRD Mini-Dev SQLite, October 2026 annotations and the official SQLite database image. The annotation revision, expected hash and database layer are pinned in `assets.py` and `pilot.py`. The data remain upstream.
- **Sample:** 12 questions over four databases, with three per database. Within each database, prefer one per available difficulty label, ordering questions by a fixed hash and using remaining questions when a label has no eligible item. Eligibility requires a nonempty original gold result and successful, repeatable gold execution on all four snapshots. Selection occurs before model calls.
- **Input:** The model receives the question, its published evidence field, and database DDL. It returns one SQLite query in one attempt. The model has no database samples, gold SQL, variant data, or execution feedback. Codex uses its CLI with the shell and web search disabled. The API arms use the same text through an OpenAI-compatible completions endpoint.
- **Variants:** For each database and each of three fixed seeds, delete roughly 20% of rows from tables with no declared incoming foreign keys or triggers, using a hash of the seed, table name and row ID. Schema and source databases are untouched. The variant check rejects any newly introduced declared foreign-key violation and records the number present in the original. A deletion can change implicit relationships or other real-world properties that the schema does not declare.
- **Metrics:** Report original set-based execution accuracy as a reference. For the paired comparison use the same stricter row comparison on all four snapshots. It preserves duplicates and requires row order when the gold SQL contains a top-level `ORDER BY`. A suite pass requires success on the original and all three variants. The extra snapshots can distinguish some accidentally equivalent queries and are not a proof of SQL equivalence. Strict order comparisons can penalize valid alternative orderings of tied rows.
- **Denominator:** Every sampled question counts. Provider failures and execution failures are recorded separately. Results are descriptive for the fixed sample and should not be used as a BIRD leaderboard score.

## Reproduce

Run from this directory with Python 3.10+ and SQLite. Matplotlib is needed only for the figure.

```sh
python -m unittest -v test_pilot.py
python assets.py /path/to/run
python pilot.py --root /path/to/run prepare

python pilot.py infer --backend codex --model gpt-6.2-sol \
  < /path/to/run/prompts.jsonl > /path/to/run/codex.jsonl

python pilot.py infer --backend api --model "$DEEPSEEK_MODEL" \
  --endpoint "$DEEPSEEK_ENDPOINT" --key-env DEEPSEEK_API_KEY --reasoning-effort none --stream \
  < /path/to/run/prompts.jsonl > /path/to/run/deepseek.jsonl
python pilot.py infer --backend api --model "$QWEN_MODEL" \
  --endpoint "$QWEN_ENDPOINT" --key-env QWEN_API_KEY --disable-thinking \
  < /path/to/run/prompts.jsonl > /path/to/run/qwen.jsonl

python pilot.py --root /path/to/run score /path/to/run/codex.jsonl \
  /path/to/run/deepseek.jsonl /path/to/run/qwen.jsonl
python figure.py /path/to/run/scores.jsonl /path/to/run/sql_pilot
```

The annotation source is [BIRD Mini-Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev). The extra-snapshot design follows the principle of [test-suite evaluation for text-to-SQL](https://aclanthology.org/2020.emnlp-main.29/).
