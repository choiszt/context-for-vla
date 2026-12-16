# Results

Run `python3 results/main_table.py` from the repository root to display the main table.
The script checks the 16 instruction-only baselines and 144 content gains in [policies.csv](policies.csv).
It uses the Python standard library. Add `--benchmark RoboMME` to display one benchmark.

## How to read the results

[closed_loop.csv](closed_loop.csv) contains all 12 rows of the main planner comparison.
In panel (a), compare the 9B rows with the 9B baseline, and the 27B row with the joint-batch baseline.
Panels (b) and (c) have their own baselines. Rounding can make the last digit of a reported
gain differ from the difference of the displayed rates.

[policies.csv](policies.csv) covers 453 policies from the original experiments across 6 families (GR00T N1.6, Hy-VLA, NEO-VLA, OpenVLA-OFT, X-VLA, π0.5).
It includes the main table and additional controls. See the separate planner table for the 27B comparison.

## Policy columns

| Column | Meaning |
|---|---|
| `benchmark`, `model_family` | where the policy was trained and evaluated, and which VLA it is |
| `information_level`, `context_kind`, `context` | the extra text the policy reads, in the paper's terms |
| `condition_code` | the same condition in the code's naming, see [docs/naming.md](../docs/naming.md) |
| `data_share_pct`, `training_variant`, `seed` | share of the demonstrations used, recipe variant, training seed |
| `success_rate_pct` | success rate of the policy's own final closed-loop evaluation, in percent |
| `gain_vs_instruction_only_pts` | gain over the instruction-only policy in percentage points |
| `gain_source` | `paper` for a gain reported in the paper, `final_evaluation` for a difference between final evaluation scores, blank if no gain is available |
| `prompt_tokens` | mean number of prompt tokens the policy reads (instruction plus context) |
| `reported_in` | the result of the paper that uses the policy, by topic |
| `eval_episodes`, `eval_ci95_pts` | number of evaluation episodes and the half-width of the 95% interval |
| `train_steps`, `global_batch_size`, `learning_rate`, `text_token_limit`, `eval_action_steps_executed` | training and evaluation settings |
| `base_model`, `upstream_code` | the pre-trained weights and the upstream code commit the policy starts from |

A policy's own evaluation and the paired evaluation in the paper can come from different batches.
Use the reported gain for the main table. For example, the π0.5 appearance policy on RoboMME scored
17.4% in its own evaluation, while the paper reports a paired gain of 1.9 points. Subtracting the
displayed 15.1% instruction-only result from 17.4% mixes evaluations.

The two policies trained on 9B planner outputs have no standalone success rate in this file.
Their scores are in panel (a) of the planner table. Other empty cells indicate unavailable values.

`context_examples.json` holds the example texts: per benchmark and kind of context (`benchmarks`), the definitions
of the kinds (`subtypes`), the writing-format variants of one RoboMME memory text (`formats`) and the LIBERO status
text in natural language and as code (`status`), each with its prompt token count.
[docs/examples.md](../docs/examples.md) shows the same texts as tables.
