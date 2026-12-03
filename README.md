# What Should a Planner Tell an Action Model?

**An Empirical Study of Context Conditioning in Vision-Language-Action Models**

Shuai Liu<sup>1</sup>, Jiawei Gu<sup>2</sup>, Siyao Li<sup>1</sup>, Lingdong Kong<sup>3</sup>, Jingkang Yang<sup>1</sup>, Ziwei Liu<sup>1</sup>

<sup>1</sup>S-Lab, Nanyang Technological University &nbsp; <sup>2</sup>University of Washington &nbsp; <sup>3</sup>National University of Singapore

[Project page](https://choiszt.github.io/context-for-vla) &nbsp;|&nbsp; Paper (link to be added) &nbsp;|&nbsp; Training logs (to be opened) &nbsp;|&nbsp; Planner checkpoints (to be released)

In agentic robotic systems, a vision-language model (VLM) planner can call a vision-language-action (VLA) model as a tool to execute instructions. This division of labor raises a natural question: what should the VLM tell the VLA? Existing work shows that added text can help, but bundles text cues, phrasings, and training recipes together without isolating what actually matters. To uncover the properties of context conditioning in VLAs, we decompose context into four levels (perception, knowledge, memory, and prediction) and vary one factor at a time across six VLA families and three benchmarks through controlled experiments. Across the tested settings, we find that (1) visible details fail and only unobserved information helps when trained in; (2) VLAs encode useless text anyway, with layer-wise probing showing even zero-gain text carried into action prediction; (3) redundant context is not free, as longer rewrites and alternative formats add no consistent gain, yet success can still drop by up to 91 points when it is removed; and (4) VLAs must be trained on planner outputs, turning closed-loop regressions under oracle-trained policies into gains of up to 35 points across 9B and 27B planners. Together, these findings guide planner-to-VLA interface design: pass only action-relevant information the policy cannot see or infer, avoid redundant or unnecessarily long text, and train VLAs on the deployed planner's own outputs.

## Findings

1. **Tell the action model what it cannot see or infer, and train it in.** Text that restates the visible scene adds at most 3.8 points, whereas hidden history adds up to 57.0 and next-action prediction up to 54.3; which field helps depends on the variable each task hides, and only once the policy is trained with the text.
2. **Write short, plain text and spend tokens on missing information.** Gains follow the new action-relevant information a text adds: 2–4× rewrites, JSON or code formatting, and 10× more demonstrations cannot replace missing information, and higher precision helps only where it disambiguates targets.
3. **Redundant context is not a free lunch, and becomes a net liability at deployment.** Under oracle text, restating visible details adds almost zero gain yet still locks policies into strong content and format dependence (64 of 66 cross-format cells drop, and removal costs over 17 points in three families); when paired with a real VLM planner, writing finer and more numerous fields raises planner error rates, turning redundant text into a net performance loss.
4. **Train the policy on the planner's own text, not on ground truth.** With the same VLM planner at deployment, policies trained on the planner's own outputs align training and deployment distributions, gaining +15.4 to +34.9 points on RoboMME across both 9B and 27B scales, whereas ground-truth-trained policies fall below instruction-only baselines.

## What a policy is told: four levels of context

Every policy reads the benchmark instruction plus, optionally, one kind of extra text. The paper groups that text by
where its information comes from. The examples below are real texts from one moment of one episode.

| Level | Kind of context | What it states | Example |
|---|---|---|---|
| L1 Perception | Appearance | what each object looks like (color; plus shape and material; plus pose and state) | `a white and black bowl; a white and red plate` |
| L1 Perception | Object state | the current state of objects (pressed or not, open or closed, held or not) | `the toaster oven door is closed` |
| L1 Perception | Spatial layout | where the objects are (names, image quadrants or coordinates) | `the black bowl is right of the plate` |
| L1 Perception | Robot state | the robot itself (gripper position, open or closed) | `the gripper is closed, holding the black bowl` |
| L2 Knowledge | Object properties | commonsense properties of a visible object (e.g. whether it can go in the microwave) | `the plate is washable and microwavable` |
| L3 Memory | Past actions | how far the task has got: which steps are done, how many repetitions | `pressed 2 buttons` |
| L3 Memory | Past observations | what was seen earlier and is no longer visible (where an object was hidden, which object was highlighted) | `the blue cube was hidden under the container now at <90, 166>` |
| L3 Memory | Demonstration | what the opening demonstration video showed (4 imitation tasks) | — |
| L4 Prediction | Next step | the sub-task to carry out now (object by name, ordinal or coordinates) | `pick up the container that hides the blue cube` |
| L4 Prediction | Remaining steps | the sub-tasks that follow | `put down the container, then pick up the container that hides the green cube` |
| L4 Prediction | Motion direction | the direction of the next motion | `move above it, then lower the gripper` |
| L4 Prediction | Displacement | the offset to the next grasp or release point (centimetres, or coarse directions) | `move 4 cm forward and 14 cm down` |

[docs/examples.md](docs/examples.md) shows the full text of every kind on each benchmark with its token count,
and the writing-format variants (JSON, code, by name or by coordinates); the same data is in
[results/context_examples.json](results/context_examples.json).
[docs/naming.md](docs/naming.md) maps these names to the condition codes used in the code
(`C[content]_F[format]_ENV_DATA_MODEL`).

## What is in this repository

| Path | Contents |
|---|---|
| [docs/code-map.md](docs/code-map.md) | The pipeline from simulator state to text to policy, with a link to the file that implements each step. Start here. |
| [docs/naming.md](docs/naming.md), [docs/examples.md](docs/examples.md) | How the code names a condition and how that maps to the paper's levels; example texts of every kind of context. |
| [results/](results/) | One row per reported policy: benchmark, model family, context, tokens, success rate and gain over the instruction-only policy. |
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
| `scripts/part2/` | The planner: observation-only harness, the VLM that writes the context (schema, fine-tuning data format, generation, scoring), closed-loop runners. The fine-tuning scripts will come with the planner checkpoints. |

The code part is 554 files.

## Using the code

This is the research code as it was run for the paper, not a packaged library. What to expect:

- **Paths.** Nothing is hard-wired to our machines. The project root is read from the environment variable
  `CVLA_ROOT` (`datasets/`, `runs/`, `weights/`, `envs/`, `cache/` and `third_party/` sit next to `scripts/`). Each
  Python module that needs it defines `CVLA_ROOT = os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')`.
  Simulator and model runtimes default to directories under `/tmp/context-vla-*`.
- **Directory names.** Files keep the paths of our working tree because modules import each other by path. Some
  directories are named after the experiment round that introduced them (`w1`, `w8`, `s1j`, ...);
  [docs/code-map.md](docs/code-map.md) is the map.
- **Not included.** Job submission, scheduling, per-job launch wrappers, evaluation bundles, the evaluation
  serving layer and monitoring are specific to our compute platform and are left out, together with scripts whose
  comments are still working notes. Comments in the remaining files still mention those scripts and our
  run-directory layout (`run.json`, attempts, shards).
  As a result, about 81 of the 544 Python files import a module that is not here (5 of the 129 files listed in the code map among them). Datasets, checkpoints, run directories and logs are not in the repository either, and the
  scripts behind the paper's figures will follow.
- **Upstream code** is used at fixed commits (table below) and is not vendored. [NOTICE.md](NOTICE.md) lists the
  files that restate or adapt parts of it.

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

Pre-trained weights come from the upstream releases: π0.5 `pi05_base` and `pi05_libero`, GR00T-N1.6-3B, X-VLA-Pt,
openvla-7b, Hy-Embodied-0.5-VLA-UMI, NEO-VLA stage 2, and the official RoboMME and RoboCasa365 π0.5 baselines.

## Results and training logs

[results/policies.csv](results/policies.csv) lists the policies reported in the paper, one row each, with the
success rate of the policy's own final evaluation. Loss curves of the same policies will be opened as a Weights &
Biases project together with the paper.

## Citation

```bibtex
@article{liu2026planner,
  title   = {What Should a Planner Tell an Action Model? An Empirical Study of Context Conditioning in Vision-Language-Action Models},
  author  = {Liu, Shuai and Gu, Jiawei and Li, Siyao and Kong, Lingdong and Yang, Jingkang and Liu, Ziwei},
  year    = {2026}
}
```

## Licence and acknowledgements

The licence of this repository will be added with the public release. Parts that derive from other projects stay
under their licences, see [NOTICE.md](NOTICE.md). We thank the authors of openpi, Isaac-GR00T, Hy-Embodied, X-VLA,
OpenVLA-OFT, NEO, LIBERO, LIBERO-Mem, LIBERO-Plus, LIBERO-PRO, RoboMME and RoboCasa for releasing their code,
models and benchmarks.
