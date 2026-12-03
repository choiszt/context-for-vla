# Notice

Code, context examples and results of "What Should a Planner Tell an Action Model? An Empirical Study of Context
Conditioning in Vision-Language-Action Models".

Copyright 2026 The Context-for-VLA Authors

Licensed under the Apache License, Version 2.0 (the "License"); you may not use the files of this repository except
in compliance with the License. A copy of the License is in [LICENSE](LICENSE) and at
<https://www.apache.org/licenses/LICENSE-2.0>. Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
either express or implied. See the License for the specific language governing permissions and limitations under
the License.

## Third-party code in this repository

Most files are our own. The files below contain code that was reimplemented or copied, with changes, from the upstream
projects named here; those parts stay under the upstream licence. The upstream repositories themselves are not part
of this repository (see the README for the pinned commits).

| File | What is derived | Upstream | Licence |
|---|---|---|---|
| `scripts/oft/oft_model.py` | `l1_forward`: the L1-regression forward pass of `finetune.run_forward_pass` (about 30 lines), with the hidden-state selection changed for our action dimensions; the LoRA and action-head setup follows `vla-scripts/finetune.py` | [moojink/openvla-oft](https://github.com/moojink/openvla-oft) @ `e4287e9` | MIT, Copyright (c) 2025 Moo Jin Kim, Chelsea Finn, Percy Liang |
| `scripts/xvla/xvla_model.py` | `block_forward`, `forward_vlm` and `transformer_forward` of the wrapper (the upstream transformer block, VLM and action-transformer forward passes, with an optional key mask for prompts longer than 50 tokens), the training loss of `XVLA.forward` and the sampling loop of `XVLA.generate_actions`, and the language encoding and optimizer setup restated from upstream | [2toINF/X-VLA](https://github.com/2toINF/X-VLA) @ `6bc2513` | Apache License 2.0 |
| `scripts/groot/h16/robocasa_eval.py` | the per-task episode loop, observation conversion and success check follow `examples/robocasa/main.py`; we added text conditions, paired seeds and per-episode records | [robocasa-benchmark/openpi](https://github.com/robocasa-benchmark/openpi) @ `5a6beda` | Apache License 2.0 |
| `scripts/hyvla/hyvla_model.py` | runtime patches of upstream functions (language preparation, action dimension, checkpoint saving) that restate parts of their bodies | [Tencent-Hunyuan/Hy-Embodied-0.5-VLA](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA) @ `af57e75` | Apache License 2.0, Copyright (C) 2026 Tencent |
| `scripts/oft/cvla_oft_data.py` | NumPy reimplementations of the OpenVLA-OFT data path: image augmentation with OFT's settings (from dlimp `augment_image`), centre crop, action / proprioception (un)normalisation and the padded collator | [moojink/openvla-oft](https://github.com/moojink/openvla-oft) @ `e4287e9`; [kvablack/dlimp](https://github.com/kvablack/dlimp) | MIT (openvla-oft); Apache License 2.0 (dlimp) |
| `scripts/oft/cvla_oft_data.py` | `window_stats`: the quantile rule of the RoboMME authors' dataset-statistics script | [RoboMME/robomme_policy_learning](https://github.com/RoboMME/robomme_policy_learning) @ `ecf086c` | Apache License 2.0 |
| `scripts/info_probe/extract_hy.py` | the prefix pass of `HyVLAFlowMatching.embed_prefix` / `sample_actions`, restated to read the features at the action-expert input | [Tencent-Hunyuan/Hy-Embodied-0.5-VLA](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA) @ `af57e75` | Apache License 2.0, Copyright (C) 2026 Tencent |
| `scripts/hyvla/hyvla_policy.py`, `scripts/hyvla/cvla_hyvla_data.py`, `scripts/xvla/xvla_policy.py`, `scripts/oft/oft_policy.py` | `resize_with_pad`: the image resize-with-padding of `openpi_client.image_tools` | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) @ `215abfb` | Apache License 2.0 |
| `scripts/info_probe/extract_pi05.py` | the π0.5 prefix / action-expert forward pass, restated to read the features at the action-expert input | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) @ `215abfb` | Apache License 2.0 |
| `scripts/info_probe/extract_oft.py` | the OpenVLA-OFT forward pass up to the action head, restated to read its input features | [moojink/openvla-oft](https://github.com/moojink/openvla-oft) @ `e4287e9` | MIT, Copyright (c) 2025 Moo Jin Kim, Chelsea Finn, Percy Liang |
| `scripts/hyvla/cvla_hyvla_data.py` | the training-time image augmentation of the Hy-Embodied data pipeline, reimplemented | [Tencent-Hunyuan/Hy-Embodied-0.5-VLA](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA) @ `af57e75` | Apache License 2.0, Copyright (C) 2026 Tencent |
| `scripts/neo/neo_policy.py` | `extrinsics_6` (camera pose encoding, after `rotation_from_extrinsics_6` of the NEO bench client) and the action decoding rule of its bench policy | [EvolvingLMMs-Lab/NEO](https://github.com/EvolvingLMMs-Lab/NEO) @ `57e21d6` | Apache License 2.0 |
| `scripts/info_probe/extract_neo.py` | the action-expert forward pass, restated to read the features at its input | [EvolvingLMMs-Lab/NEO](https://github.com/EvolvingLMMs-Lab/NEO) @ `57e21d6` | Apache License 2.0 |
| `scripts/w8/robocasa/robocasa_steps.py` | the success conditions of the 32 RoboCasa365 tasks (`_check_success`, state updates) rewritten over our per-step signals, some close to the task sources | [robocasa/robocasa](https://github.com/robocasa/robocasa) @ `456174f` | MIT, Copyright (c) 2026 the RoboCasa Team |
| `scripts/w8/robocasa/c8c9-category-properties.json` | object-category properties (cookable, washable, graspable, ...) taken from RoboCasa's object category registry | [robocasa/robocasa](https://github.com/robocasa/robocasa) @ `456174f` | MIT, Copyright (c) 2026 the RoboCasa Team |
| `scripts/w8/robocasa/robocasa_subtask_v2.py` | the static language templates of the official RoboCasa skill vocabulary (the phrase table) | [robocasa/robocasa](https://github.com/robocasa/robocasa) @ `456174f` | MIT, Copyright (c) 2026 the RoboCasa Team |
| `scripts/w1/robocasa_context.py`, `scripts/w8/robocasa/robocasa_context_v23.py` | the containment test of `object_utils.obj_inside_of`, restated for one interior region | [robocasa/robocasa](https://github.com/robocasa/robocasa) @ `456174f` | MIT, Copyright (c) 2026 the RoboCasa Team |
| `scripts/run_libero_condition_pilot.py`, `scripts/run_ladder_eval.py` | the LIBERO evaluation loop of `examples/libero/main.py` (environment set-up, observation conversion, action chunks), extended with text conditions | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) @ `215abfb` | Apache License 2.0 |
| `scripts/w1/robomme_eval_w1.py` | the evaluation protocol of `examples/robomme/eval.py` and its environment runner | [RoboMME/robomme_policy_learning](https://github.com/RoboMME/robomme_policy_learning) @ `ecf086c` | Apache License 2.0 |
| `scripts/phase0/robocasa_obs.py` | the observation and action conventions of `examples/robocasa/main.py` | [robocasa-benchmark/openpi](https://github.com/robocasa-benchmark/openpi) @ `5a6beda` | Apache License 2.0 |
| `scripts/info_probe/extract_groot.py` | `Gr00tPolicy._get_action` up to the model call, restated to read the features at the action-head input | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) @ `9b37aa1` | Apache License 2.0 |
| `scripts/liberomem/lmem_common.py` | the per-task evaluation horizons (`TASK_LENGTHS`) of the benchmark authors' evaluation script | [libero-mem/libero-mem](https://github.com/libero-mem/libero-mem) @ `0eee0de` | MIT, Copyright (c) 2023 Lifelong Robot Learning |
| `scripts/xvla/cvla_xvla_data.py` | the training-time `ColorJitter` of the X-VLA pipeline (brightness, contrast, saturation in random order), reimplemented in NumPy with a per-sample random generator | [2toINF/X-VLA](https://github.com/2toINF/X-VLA) @ `6bc2513` (transform); [pytorch/vision](https://github.com/pytorch/vision) (`ColorJitter` semantics) | Apache License 2.0 (X-VLA); BSD 3-Clause (torchvision) |
| `scripts/groot/launch_finetune_ctx.py` | mirrors `gr00t/experiment/launch_finetune.py` (the same configuration CLI and config assembly) and adds switches for the language input, the seed and the trainable parts | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) @ `9b37aa1` | Apache License 2.0 |
| `scripts/xvla/train_xvla_ctx.py` | the training loop follows `train.py` (parameter groups and their learning rates, the two-step adaptation, gradient clipping, the flow-matching loss); data, schedule and checkpointing are ours | [2toINF/X-VLA](https://github.com/2toINF/X-VLA) @ `6bc2513` | Apache License 2.0 |
| `scripts/hyvla/train_hyvla_ctx.py` | the training loop follows `hy_vla/train.py` (bf16 casting, optimizer over all trainable parameters, flow-matching loss); data, learning-rate schedule and checkpointing are ours | [Tencent-Hunyuan/Hy-Embodied-0.5-VLA](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA) @ `af57e75` | Apache License 2.0, Copyright (C) 2026 Tencent |
| `scripts/oft/train_oft_ctx.py` | the training loop follows `vla-scripts/finetune.py` (the L1-regression fine-tuning recipe); data, batching and checkpointing are ours | [moojink/openvla-oft](https://github.com/moojink/openvla-oft) @ `e4287e9` | MIT, Copyright (c) 2025 Moo Jin Kim, Chelsea Finn, Percy Liang |
| `scripts/oft/patches/openvla-oft-cvla-constants.patch` | a patch against `prismatic/vla/constants.py`; its context lines are upstream code | [moojink/openvla-oft](https://github.com/moojink/openvla-oft) @ `e4287e9` | MIT, Copyright (c) 2025 Moo Jin Kim, Chelsea Finn, Percy Liang |

For the Apache-2.0 files: the parts listed were modified by the authors of this repository as described in the
second column. Full licence texts: MIT <https://opensource.org/license/mit>, Apache-2.0
<https://www.apache.org/licenses/LICENSE-2.0>.

## Copies, variants and files not listed above

A copy or variant of a listed file (the same file name in another directory, or with a version suffix) contains the same derived parts and is covered by the same row. Every other file was written for this study; many import or subclass the upstream projects named in the README, which are used at fixed commits and are not vendored. If you find a file that restates upstream code and is missing from the table, please open an issue.

## Licence text of moojink/openvla-oft (MIT)

```
MIT License

Copyright (c) 2025 Moo Jin Kim, Chelsea Finn, Percy Liang.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Licence text of robocasa/robocasa (MIT)

```
MIT License

Copyright (c) 2026 the RoboCasa Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

This software includes the partial implementation of Deepmind Mujoco https://github.com/deepmind/mujoco. 
Deepmind Mujoco is licensed under the Apache License, Version 2.0 (the "License");
you may not use the files except in compliance with the License. 

You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
```

## Licence text of libero-mem/libero-mem (MIT)

```
MIT License

Copyright (c) 2023 Lifelong Robot Learning

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
