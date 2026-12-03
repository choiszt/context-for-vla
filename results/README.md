# Results

`policies.csv` has one row for each of the 453 policies reported in the paper (6 model families: GR00T N1.6, Hy-VLA, NEO-VLA, OpenVLA-OFT, X-VLA, π0.5).

| Column | Meaning |
|---|---|
| `benchmark`, `model_family` | where the policy was trained and evaluated, and which VLA it is |
| `information_level`, `context_kind`, `context` | the extra text the policy reads, in the paper's terms |
| `condition_code` | the same condition in the code's naming, see [docs/naming.md](../docs/naming.md) |
| `data_share_pct`, `training_variant`, `seed` | share of the demonstrations used, recipe variant, training seed |
| `success_rate_pct` | success rate of the policy's own final closed-loop evaluation, in percent |
| `gain_vs_instruction_only_pts` | difference to the instruction-only policy trained the same way, in points |
| `prompt_tokens` | mean number of prompt tokens the policy reads (instruction plus context) |
| `reported_in` | the result of the paper that uses the policy, by topic |
| `eval_episodes`, `eval_ci95_pts` | number of evaluation episodes and the half-width of the 95% interval |
| `train_steps`, `global_batch_size`, `learning_rate`, `text_token_limit`, `eval_action_steps_executed` | training and evaluation settings |
| `base_model`, `upstream_code` | the pre-trained weights and the upstream code commit the policy starts from |

Success rates compare within a benchmark. `success_rate_pct` is empty for the two policies trained on the planner's
text: they are evaluated only in closed loop with the planner, and their numbers are in the paper's closed-loop table.
Other empty cells mean the value was not recorded for that policy.

`context_examples.json` holds the example texts: per benchmark and kind of context (`benchmarks`), the definitions
of the kinds (`subtypes`), the writing-format variants of one RoboMME memory text (`formats`) and the LIBERO status
text in natural language and as code (`status`), each with its prompt token count.
[docs/examples.md](../docs/examples.md) shows the same texts as tables.
