# Reading and running the code

For a local check, run `python3 results/main_table.py` from the repository root. The script reads
the bundled CSV with the Python standard library. It needs no model weights or simulator.

For training and evaluation, [code-map.md](code-map.md) connects each part of the method to the source.
These are selected research scripts. The full training and evaluation infrastructure is not included.

## Render a RoboMME prompt

Run this in the repository root with Python 3.9 or later. It combines the progress and memory fields
from the same example, calls the original [prompt renderer](../scripts/w1/robomme_context.py) and
checks its output against the stored default memory prompt. It starts from the recorded fields,
so it does not need a simulator.

```python
import json
from pathlib import Path
from scripts.w1.robomme_context import render_prompt

data = json.loads(Path("results/context_examples.json").read_text(encoding="utf-8"))
example = data["benchmarks"]["RoboMME"]
progress = example["rows"]["Past actions"]["context"].removeprefix("progress: ")
memory = example["rows"]["Past observations"]["context"].removeprefix("memory: ")
prompt = render_prompt("I+PM", example["instruction"], progress, memory)
reference = next(x for x in data["formats"] if x["format"] == "Memory text, default")
assert prompt == example["instruction"] + "\n" + reference["context"]
print(prompt)
```

## Paths

Set the project root from the repository directory with `export CVLA_ROOT="$PWD"`.
Place `datasets/`, `runs/`, `weights/`, `envs/`, `cache/` and `third_party/` next to `scripts/`.
Simulator and model
runtimes default to directories under `/tmp/context-vla-*`.

## Folders

Files keep the paths of our working tree because modules import each other by path. Some folders are named after
the experiment round that introduced them (`w1`, `w8`, `s1j`, ...).

| Folder | Contents |
|---|---|
| `scripts/naming/` | Condition names. |
| `scripts/` (top level), `scripts/w8/libero/`, `scripts/dyn_eval/`, `scripts/p1/` | LIBERO: text generators, writing formats, test-time texts, the π0.5 data path and training entries, the closed-loop runner. |
| `scripts/liberomem/` | LIBERO-Mem: texts, lengthened text, audit, runners. |
| `scripts/w1/`, `scripts/w8/`, `scripts/w7/`, `scripts/w7l/`, `scripts/w4/`, `scripts/p1q/`, `scripts/s1j/`, `scripts/s2/`, `scripts/r4/`, `scripts/w1frz/` | RoboMME: texts of every content, spatial precision, structure (JSON, code), lengthened and padded text, noisy text; the π0.5 data path, training and evaluation for RoboMME and RoboCasa365, including the variant with a frozen backbone. |
| `scripts/w8/robocasa/` | RoboCasa365: text generators (state, steps, displacement, appearance, properties, lengthened text). Version suffixes (`_v1` … `_v24`) are kept as they are. |
| `scripts/iprop1116/` | The object-property content on RoboMME. |
| `scripts/audit/` | The observability audit: a text may only state what the system has observed so far. |
| `scripts/caption_gen/`, `scripts/caption_api/`, `scripts/caption_assets/` | Slot templates, LLM rewrites of templates (values are filled back by code and checked), appearance labels of simulator assets. |
| `scripts/groot/`, `scripts/hyvla/`, `scripts/xvla/`, `scripts/oft/`, `scripts/neo/`, `scripts/core1/` | How the text enters the other five model families: data adapters, models, policies, checks of the converted data, and the training entries we wrote (GR00T, Hy-VLA, X-VLA, OpenVLA-OFT). |
| `scripts/libero_plus/`, `scripts/libplus_split/` | LIBERO-Plus and LIBERO-PRO perturbation evaluation. |
| `scripts/info_probe/`, `scripts/info_metric/` | Information read-outs: input-side information of a text, feature-side and layer-wise probes. |
| `scripts/part2/` | The planner: observation-only harness, the VLM that writes the context (schema, fine-tuning data format, generation, scoring), closed-loop runners. |

The `scripts/` directory contains 554 research files.

## Not included

- Job submission, scheduling, per-job launch wrappers, evaluation bundles, the evaluation serving layer and
  monitoring are specific to our compute platform and are left out, together with scripts whose comments are still
  working notes. Comments in the remaining files still mention those scripts and our run-directory layout
  (`run.json`, attempts, shards). A static scan found references to omitted local modules in 81 of 544 Python files in `scripts/`. Some references are in optional code paths. Among the 129 entries in the code map, the following 5 have such references.
  - [`scripts/liberomem/lmem_eval_runner.py`](../scripts/liberomem/lmem_eval_runner.py)
  - [`scripts/part2/harness_server.py`](../scripts/part2/harness_server.py)
  - [`scripts/part2/run_p2_robocasa.py`](../scripts/part2/run_p2_robocasa.py)
  - [`scripts/part2/vlm_frames.py`](../scripts/part2/vlm_frames.py)
  - [`scripts/part2/vlm_sft_data.py`](../scripts/part2/vlm_sft_data.py)
- Datasets, checkpoints, run directories and logs. The texts are regenerated from the benchmarks' demonstrations by
  the generators above.
- Planner fine-tuning scripts and plotting scripts for the paper figures.

## Upstream code

Upstream code is used at fixed commits and is not vendored. [NOTICE.md](../NOTICE.md) lists the files that restate
or adapt parts of it.

| Component | Repository | Commit |
|---|---|---|
| openpi (π0.5) | https://github.com/Physical-Intelligence/openpi | `215abfb217dbac7d5f1273282331b9b1866c0479` |
| LIBERO (openpi submodule) | https://github.com/Lifelong-Robot-Learning/LIBERO | `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c` |
| openpi, RoboCasa365 fork | https://github.com/robocasa-benchmark/openpi | `5a6beda9ff99da30b4e1b59320f6a32971d7c397` |
| RoboCasa | https://github.com/robocasa/robocasa | `456174f62b89b8fca99eaaf33949c29fec9cfc2a` |
| robosuite | https://github.com/ARISE-Initiative/robosuite | `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` |
| RoboMME benchmark | https://github.com/RoboMME/robomme_benchmark | `36845c8857b0318ade4c7a2ba2b07104c52f78f0` |
| RoboMME policy learning | https://github.com/RoboMME/robomme_policy_learning | `ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b` |
| Isaac-GR00T (N1.6, branch `n1d6`) | https://github.com/NVIDIA/Isaac-GR00T | `9b37aa1ce69c73c6d165233fa88128283bba4508` |
| Hy-Embodied-0.5-VLA | https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA | `af57e7507ec5964b52fdf6296741e553cbcd3288` |
| X-VLA | https://github.com/2toINF/X-VLA | `6bc2513f5f1cbec715cc668b414392a6cae5c671` |
| OpenVLA-OFT | https://github.com/moojink/openvla-oft | `e4287e94541f459edc4feabc4e181f537cd569a8` |
| transformers fork used by OpenVLA-OFT | https://github.com/moojink/transformers-openvla-oft | `bc339d9ad707454c0c115970db43c260067c61ab` |
| NEO-VLA code | https://github.com/EvolvingLMMs-Lab/NEO | `57e21d6bf80d` |
| NEO-VLA weights (stage 2) | https://huggingface.co/weepiess2383/NEO-VLA | `322e888c0a6c97daad92ef151504c420dc9843f5` |
| LIBERO-Mem | https://github.com/libero-mem/libero-mem | `0eee0defa4024e51511b6e15a79f30e9620209de` |
| LIBERO-Plus | https://github.com/sylvestf/LIBERO-plus | default branch as cloned on 2026-09-29 |
| LIBERO-PRO | https://github.com/Zxy-MLlab/LIBERO-PRO | default branch as cloned on 2026-09-29 |

## Pre-trained weights

Pre-trained weights come from the upstream releases: π0.5 `pi05_base` and `pi05_libero`, GR00T-N1.6-3B, X-VLA-Pt,
openvla-7b, Hy-Embodied-0.5-VLA-UMI, NEO-VLA stage 2, and the official RoboMME and RoboCasa365 π0.5 baselines.
