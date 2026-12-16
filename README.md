<h1 align="center">What Should a Planner Tell an Action Model?</h1>

<h3 align="center">An Empirical Study of Context Conditioning in Vision-Language-Action Models</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2612.23105"><img src="https://img.shields.io/badge/arXiv_2612.23105-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv 2612.23105"></a>
  <a href="https://arxiv.org/pdf/2612.23105"><img src="https://img.shields.io/badge/Paper_PDF-A33C32?style=for-the-badge" alt="Paper PDF"></a>
  <a href="https://choiszt.github.io/context-for-vla/"><img src="https://img.shields.io/badge/Project_Page-1D5FD0?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://wandb.ai/choiszt/context-for-vla-paper"><img src="https://img.shields.io/badge/W%26B-252830?style=for-the-badge&logo=weightsandbiases&logoColor=FFBE00" alt="W&amp;B"></a>
</p>

<p align="center">
  🤗 <a href="https://huggingface.co/collections/Choiszt/context-for-vla-6b2260a3ec144a02458752b7">HF Collection</a> &nbsp;·&nbsp; <a href="https://huggingface.co/Choiszt/Context-for-VLA-Planner-9B">Planner 9B</a> &nbsp;·&nbsp; <a href="https://huggingface.co/Choiszt/Context-for-VLA-Planner-27B">Planner 27B</a> &nbsp;·&nbsp; <a href="https://huggingface.co/datasets/Choiszt/Context-for-VLA-Annotations">Annotations</a> &nbsp;·&nbsp; <a href="https://huggingface.co/datasets/Choiszt/Context-for-VLA-Planner-SFT">Planner SFT</a> &nbsp;·&nbsp; <a href="https://huggingface.co/datasets/Choiszt/Context-for-VLA-Results">Training curves &amp; results</a>
</p>

<p align="center">
  Shuai&nbsp;Liu<sup>1</sup>, Jiawei&nbsp;Gu<sup>2</sup>, Li&nbsp;Siyao<sup>1</sup>, Lingdong&nbsp;Kong<sup>3</sup>, Jingkang&nbsp;Yang<sup>1</sup>, Ziwei&nbsp;Liu<sup>1,✉</sup><br>
  <sup>1</sup>S-Lab,&nbsp;Nanyang&nbsp;Technological&nbsp;University &nbsp; <sup>2</sup>University&nbsp;of&nbsp;Washington &nbsp; <sup>3</sup>National&nbsp;University&nbsp;of&nbsp;Singapore<br>
  <sub>✉ Corresponding author</sub>
</p>

<p align="center"><img src="assets/overview.gif" width="100%" alt="Animated overview. The question: what should a planner tell an action model, among four levels of context (perception, knowledge, memory, prediction)? Finding 1: Visible details fail; only unobserved information helps. Text that restates the visible scene adds at most 3.8 points; hidden history adds up to 57.0 and next-action prediction up to 54.3. Finding 2: VLAs encode useless text anyway. Zero-gain perception text still reaches the action head, raw memory mostly does not, and explicit action guidance does. Finding 3: Redundant context is not free. Rewrites four times longer change success by −8.4 to +1 points, and 64 of 66 cross-format cells fall below their training format. Finding 4: Training on planner outputs helps with full context. With a Qwen3.5-9B providing full context on seven RoboMME tasks, a policy trained on the planner's own text reaches 52.0% (π0.5) and 25.1% (GR00T), against 17.1% and 9.7% for the instruction-only policy."></p>

## Quick start

From the repository root, display the main results with Python 3.8 or later.

```sh
python3 results/main_table.py
python3 results/main_table.py --benchmark RoboMME
```

This reads the published numbers and checks that each expected entry appears once. It needs no GPU, simulator or additional packages. [Render a RoboMME prompt](docs/setup.md#render-a-robomme-prompt) with the original generator, or explore the [research pipeline](docs/code-map.md) and [dependencies](docs/setup.md). The release includes selected research scripts and omits some local helpers and launch infrastructure.

## 💡 The question

In agentic robotic systems, a vision-language model (VLM) planner can call a vision-language-action (VLA) model as a tool to execute instructions. **What should the VLM tell the VLA?**

Consider a robot that must lift the container hiding a red cube. A description of the three visible containers leaves the choice unresolved. A planner that remembers the cube’s location can tell the robot which container to lift. [Try the example](https://choiszt.github.io/context-for-vla/#question).

We vary the content and format of the text across six VLA families (π<sub>0.5</sub>, GR00T N1.6, Hy-VLA, X-VLA, OpenVLA-OFT and NEO-VLA). The main study uses LIBERO, RoboMME and RoboCasa365, with LIBERO-Mem as an additional test of hidden history. We compare policies within each family, probe how much action information reaches the action head, and test fine-tuned VLM planners in closed loop.

<p align="center"><img src="assets/teaser.png" width="100%" alt="A VLM planner observes the scene and calls a VLA as the actor. Beyond the instruction it can pass down four levels of context: perception, knowledge, memory and prediction."></p>

### Four levels of context

| Level | Context | Excerpt |
|---|---|---|
| **L1 Perception**<br>what the current view shows | Appearance | `the gray kettle` |
|  | State, Layout, Robot | `is at <67, 119>; ...` |
| **L2 Knowledge**<br>commonsense properties of visible objects | Object Properties | `the kettle is washable` |
| **L3 Memory**<br>what was observed or done before the current step | Past Actions | `pressed the button` |
|  | Past Observations | `the red cube was hidden ...` |
| **L4 Prediction**<br>what the robot should do next, up to the 3D offset to the next grasp or release | Next Step | `pick up the container` |
|  | Remaining Steps | `then press the button` |
|  | Motion Direction | `move above it` |
|  | Displacement | `7 cm left and 12 cm down` |

We vary **precision**, **length** and **structure** one factor at a time. Precision varies how specifically a target is identified, whereas length and structure express the same facts differently. [See example prompts and token counts](docs/examples.md).

## 🔑 Findings

**1. Visible details fail; only unobserved information helps.** Test-time context goes unused, and restating what is already visible adds at most 3.8 points even after training. Large gains come only from hidden history or unresolved next actions (over 50 points), where which field helps depends on the variable each task hides.

> **Rule 1.** Tell the action model what it cannot see or infer, and train it in.

**2. VLAs encode useless text anyway.** Layer-wise probing shows that every family encodes trained context early, and even zero-gain text reaches the action head. It fails to help not because the model ignores it, but because it merely repeats what the camera images already show. Differences across families emerge deeper in the network, where additional action information decoded at the action head correlates positively with policy performance.

> **Rule 2.** Complete the reasoning in the planner; pass explicit action guidance rather than raw memory.

**3. Redundant context is not free.** Longer rewrites (2–4×), alternative formats, and data scaling cannot replace missing information. Yet policies bind tightly to every text seen during training, so removing or reformatting even zero-gain context causes steep drops.

> **Rule 3.** Write short, plain text and drop zero-gain fields; redundant context is a net liability.

**4. Training on planner outputs helps with full context.** In our main comparison on seven RoboMME tasks, training on full outputs from 9B and 27B planners improves success by 15.4 to 34.9 points over instruction only. With just the current subgoal, policies trained on ground-truth subgoals already benefit from either planner.

> **Rule 4.** Match VLA training to the context the planner provides.

## 📊 Results

### More information raises success, longer text does not

On RoboMME, increasing the share of *L3 Memory* information from 0% to 100% at a fixed length of roughly 74 tokens raises success and lowers training loss. Holding content fixed, 2× and 4× meaning-preserving rewrites yield no consistent gain across all four benchmarks (−8.4 to +1 point at 4×). [Compare the two controls](https://choiszt.github.io/context-for-vla/#f1-length).

### Which context helps?

On LIBERO-Mem, both π<sub>0.5</sub> and GR00T gain more from past actions on put-back tasks and more from past observations on swap and rotation tasks. Among single-field contexts, <em>L4 - Displacement</em> has the broadest reach: on RoboMME's eight occlusion and video target-selection tasks, six-family mean success reaches 80.9% with <em>L4 - Displacement</em> versus only 22.2% with <em>L3 - Past Observations</em>. The same property defines its boundary: a single 3D offset cannot represent multi-waypoint routing (<code>PatternLock</code>, <code>RouteStick</code>), where symbolic <em>L4 - Next Step</em> dominates, or multi-stage contact (<code>InsertPeg</code>), which requires combined memory and prediction.

<p align="center"><img src="assets/main_results.png" width="100%" alt="Main results: for each benchmark and model family, the success of the instruction-only policy and the gain in points of a policy post-trained with one kind of context. L1 Perception and L2 Knowledge stay near zero on all three benchmarks; L3 Memory and L4 Prediction add up to 54.3 points on RoboMME and up to 19.1 on RoboCasa365. The numbers follow as text below."></p>

**Instr.** reports baseline success (%). Each other entry gives the change in percentage points for one context sub-type relative to the instruction-only policy of the same family. Shading marks changes of 1–2×, 2–5× and ≥5× the reference for training variability. We use the largest observed standard deviation of paired gains across seeds as a reference for training variability (2.6 points on LIBERO, 2.9 on RoboMME). For RoboCasa365 the 3.8-point reference comes from a separate 16-task evaluation. We look for effects that exceed this reference in multiple families.

<details>
<summary>The same numbers as text</summary>

<table>
<thead>
<tr><th rowspan="2">Benchmark</th><th rowspan="2">Family</th><th rowspan="2">Instr.</th><th colspan="2">L1 Perception</th><th colspan="1">L2 Knowledge</th><th colspan="2">L3 Memory</th><th colspan="4">L4 Prediction</th></tr>
<tr><th>Appearance</th><th>State, layout, robot</th><th>Object properties</th><th>Past actions</th><th>Past observations</th><th>Next step</th><th>Remaining steps</th><th>Motion direction</th><th>Displacement</th></tr>
</thead>
<tbody>
<tr><td rowspan="6"><b>LIBERO</b></td><td>π<sub>0.5</sub></td><td align="center">95.5</td><td align="center">+0.4</td><td align="center">+1.8</td><td align="center">+2.4</td><td align="center">+2.5</td><td align="center">+0.9</td><td align="center">+2.1</td><td align="center">+1.8</td><td align="center">+2.9</td><td align="center">+3.1</td></tr>
<tr><td>GR00T</td><td align="center">94.6</td><td align="center">0.0</td><td align="center">+1.5</td><td align="center">0.0</td><td align="center">+0.1</td><td align="center">−4.8</td><td align="center">−1.1</td><td align="center">+0.1</td><td align="center">+0.6</td><td align="center">+0.5</td></tr>
<tr><td>Hy&#8209;VLA</td><td align="center">94.9</td><td align="center">+0.6</td><td align="center">+1.6</td><td align="center">−0.4</td><td align="center">+0.5</td><td align="center">−0.9</td><td align="center">+0.1</td><td align="center">+1.5</td><td align="center">+2.0</td><td align="center">+2.9</td></tr>
<tr><td>X&#8209;VLA</td><td align="center">88.8</td><td align="center">−0.5</td><td align="center">−0.3</td><td align="center">−3.6</td><td align="center">−2.1</td><td align="center">−2.4</td><td align="center">−2.3</td><td align="center">−0.8</td><td align="center">−3.2</td><td align="center">−1.1</td></tr>
<tr><td>OFT</td><td align="center">91.4</td><td align="center">+1.1</td><td align="center">−1.4</td><td align="center">−5.0</td><td align="center"><b>−7.8</b></td><td align="center">+3.4</td><td align="center">−1.1</td><td align="center">+2.5</td><td align="center">+1.5</td><td align="center">−2.9</td></tr>
<tr><td>NEO&#8209;VLA</td><td align="center">94.9</td><td align="center">+1.1</td><td align="center">+0.6</td><td align="center">+1.3</td><td align="center">−0.9</td><td align="center">+1.4</td><td align="center">+1.6</td><td align="center">+0.4</td><td align="center">−0.1</td><td align="center">+1.5</td></tr>
<tr><td rowspan="6"><b>RoboMME</b></td><td>π<sub>0.5</sub></td><td align="center">15.1</td><td align="center">+1.9</td><td align="center">+0.5</td><td align="center">−0.3</td><td align="center"><b>+9.3</b></td><td align="center"><b>+29.4</b></td><td align="center"><b>+32.0</b></td><td align="center"><b>+13.5</b></td><td align="center"><b>+19.8</b></td><td align="center"><b>+48.5</b></td></tr>
<tr><td>GR00T</td><td align="center">10.4</td><td align="center">+1.8</td><td align="center">+2.5</td><td align="center">+2.0</td><td align="center"><b>+10.3</b></td><td align="center"><b>+9.4</b></td><td align="center"><b>+30.6</b></td><td align="center"><b>+15.6</b></td><td align="center"><b>+10.6</b></td><td align="center"><b>+54.3</b></td></tr>
<tr><td>Hy&#8209;VLA</td><td align="center">20.0</td><td align="center">+0.8</td><td align="center">−0.9</td><td align="center">−0.4</td><td align="center">+4.4</td><td align="center"><b>+12.6</b></td><td align="center"><b>+22.8</b></td><td align="center"><b>+8.0</b></td><td align="center"><b>+10.1</b></td><td align="center"><b>+54.3</b></td></tr>
<tr><td>X&#8209;VLA</td><td align="center">16.0</td><td align="center">+0.8</td><td align="center">+0.1</td><td align="center">−0.4</td><td align="center"><b>+6.9</b></td><td align="center">+4.0</td><td align="center"><b>+19.8</b></td><td align="center"><b>+11.4</b></td><td align="center"><b>+12.1</b></td><td align="center"><b>+46.8</b></td></tr>
<tr><td>OFT</td><td align="center">6.0</td><td align="center">−0.1</td><td align="center">+3.0</td><td align="center">+2.9</td><td align="center">+1.8</td><td align="center">+1.4</td><td align="center">+1.6</td><td align="center"><b>+7.4</b></td><td align="center"><b>+12.0</b></td><td align="center"><b>+22.9</b></td></tr>
<tr><td>NEO&#8209;VLA</td><td align="center">9.0</td><td align="center">−2.5</td><td align="center">+1.5</td><td align="center">−2.9</td><td align="center">+4.4</td><td align="center"><b>+8.0</b></td><td align="center"><b>+25.6</b></td><td align="center"><b>+11.4</b></td><td align="center"><b>+14.0</b></td><td align="center"><b>+48.8</b></td></tr>
<tr><td rowspan="4"><b>RoboCasa365</b></td><td>π<sub>0.5</sub></td><td align="center">62.0</td><td align="center">−0.9</td><td align="center">+2.7</td><td align="center">+1.3</td><td align="center">−0.5</td><td align="center">+1.7</td><td align="center">+5.8</td><td align="center">+2.2</td><td align="center">+7.3</td><td align="center">+5.3</td></tr>
<tr><td>GR00T</td><td align="center">39.5</td><td align="center">−0.3</td><td align="center">+3.3</td><td align="center">−0.3</td><td align="center">−0.2</td><td align="center">+3.1</td><td align="center">+6.7</td><td align="center">+3.4</td><td align="center">+6.7</td><td align="center"><b>+11.3</b></td></tr>
<tr><td>Hy&#8209;VLA</td><td align="center">26.2</td><td align="center">+0.2</td><td align="center">+3.0</td><td align="center">+3.8</td><td align="center">+2.8</td><td align="center">+4.7</td><td align="center"><b>+7.8</b></td><td align="center">+2.3</td><td align="center"><b>+11.6</b></td><td align="center"><b>+19.1</b></td></tr>
<tr><td>NEO&#8209;VLA</td><td align="center">49.2</td><td align="center">−0.5</td><td align="center">+3.0</td><td align="center">+0.5</td><td align="center">+4.7</td><td align="center">+3.3</td><td align="center">+3.6</td><td align="center">+4.5</td><td align="center">+3.9</td><td align="center"><b>+8.6</b></td></tr>
</tbody>
</table>

Bold values mark changes of at least twice the reference for training variability.

</details>

Unless specified, we use one training seed and evaluate 800 episodes on LIBERO and RoboMME, 200 on LIBERO-Mem and 640 on RoboCasa365. LIBERO-Mem is an additional test of hidden history and is reported separately from the main table.

**Adding context at test time vs. during training.** When instruction-only policies receive extra context at test time, success rises by at most 3.1 points across all families and texts, and <em>L4 - Displacement</em> on LIBERO lowers success in five of six families by up to 10.9 points. Post-training with the same texts adds up to +57.0 points.

<p align="center"><img src="assets/testtime_vs_trained.png" width="100%" alt="Six panels: success gain over the instruction-only baseline when the context is added at test time (hollow markers, near zero or negative) and when it is trained in (filled markers, up to 57 points)."></p>

### How well does text-level information predict gains?

The text-level readout estimates how much context improves motion prediction beyond the task, instruction and robot state. It does not see camera images. Before policy training, we can measure <i>I(C)</i> from text. Its rank correlation with success gain is 0.76 across 146 RoboMME policies and 0.53 on RoboCasa365. Excluding prediction content reduces the RoboMME correlation to 0.28 and reverses its sign on RoboCasa365.

### Closing the loop with a VLM planner

**Full context on seven RoboMME tasks.** Each row covers 350 episodes. Each Δ gives the change in percentage points from the instruction-only baseline in the same evaluation batch.

| System | π<sub>0.5</sub> | Δ | GR00T | Δ |
|---|:---:|:---:|:---:|:---:|
| Instruction only (9B batch) | 17.1 |  | 9.7 |  |
| + Qwen3.5-9B, trained on ground truth | 15.4 | −1.7 | 1.4 | −8.3 |
| + Qwen3.5-9B, trained on its text | 52.0 | +34.9 | 25.1 | +15.4 |
| Instruction only (joint batch) | 15.7 |  | 8.6 |  |
| + Qwen3.5-27B, trained on its text | 50.0 | +34.3 | 29.4 | +20.9 |

Compare the 9B rows with the 9B baseline and the 27B row with the joint-batch baseline. Training on the deployed planner’s outputs raises success by 15.4 to 34.9 points over instruction only. On RoboCasa365, training on planner output closes most of a roughly 28-point deficit but gives no clear gain over instruction only.

**Current subgoal only.** When the policy receives only the current subgoal and instruction, training on ground-truth subgoals already yields gains with either planner. Moving from 9B to 27B lowers success by 4.0 to 7.5 points in this setting. [View all closed-loop results](results/closed_loop.csv).

<details>
<summary>More closed-loop settings: the next step only on RoboMME, and LIBERO-Plus</summary>

**RoboMME, next step only**

| System | π<sub>0.5</sub> | Δ | GR00T | Δ |
|---|:---:|:---:|:---:|:---:|
| Instruction-only policy | 16.3 |  | 8.3 |  |
| + Qwen3.5-9B | 32.9 | +16.6 | 28.9 | +20.6 |
| + Qwen3.5-27B | 25.4 | +9.1 | 24.9 | +16.6 |
| + ground-truth next step | 45.7 | +29.4 | 46.9 | +38.6 |

**LIBERO-Plus, status in code format**

| System | π<sub>0.5</sub> | Δ | GR00T | Δ |
|---|:---:|:---:|:---:|:---:|
| Instruction-only policy | 83.3 |  | 70.5 |  |
| + Qwen3.5-9B | 98.7 | +15.4 | 82.1 | +11.6 |
| + Qwen3.5-27B | 100.0 | +16.7 | 91.0 | +20.5 |

These policies train on ground-truth text. Each row covers 350 episodes on seven RoboMME tasks or 78 LIBERO-Plus rephrasings with code. On LIBERO-Plus, 27B matches or exceeds 9B with code, where structured predicates replace the rephrased instruction.

</details>

## 📦 Research materials

- [Policy results](results/policies.csv) cover 453 policies. The [data guide](results/README.md) explains the evaluation batches and the gain columns.
- [Planner 9B](https://huggingface.co/Choiszt/Context-for-VLA-Planner-9B) and [Planner 27B](https://huggingface.co/Choiszt/Context-for-VLA-Planner-27B) are the fine-tuned Qwen3.5 checkpoints. Each model card includes the RoboMME prompts.
- [Frame annotations](https://huggingface.co/datasets/Choiszt/Context-for-VLA-Annotations) provide reference context for 13,597,684 frames from 19,917 demonstrations across all four benchmarks.
- [Planner SFT](https://huggingface.co/datasets/Choiszt/Context-for-VLA-Planner-SFT) provides the prompts, targets and image indices for 34,338 training calls and 1,791 validation calls. Each call has a natural-language and a code-style example. The data cards explain how to align frames with the original demonstrations.
- [Training curves and results](https://huggingface.co/datasets/Choiszt/Context-for-VLA-Results) include 711,914 logged steps. Use `policy_id` to join the curves to the [policy table on Hugging Face](https://huggingface.co/datasets/Choiszt/Context-for-VLA-Results/blob/main/data/policies.csv).
- [Planner results](results/closed_loop.csv) give the full-context, next-step and LIBERO-Plus comparisons.
- [Context examples](docs/examples.md) include prompt lengths and format variants, also available as [JSON](results/context_examples.json).
- [Interactive training curves](https://choiszt.github.io/context-for-vla/#logs) show loss by benchmark, model family and context. [W&B](https://wandb.ai/choiszt/context-for-vla-paper) has the recorded training metrics for all 453 policies. Loss definitions differ across model families.

## 🧭 Pointers

| Where | What is there |
|---|---|
| [`docs/code-map.md`](docs/code-map.md) | **Start here.** The pipeline from simulator state to text to policy, with the file behind each step. |
| [`docs/examples.md`](docs/examples.md) | Example prompts, token counts and format variants by benchmark. |
| [`docs/naming.md`](docs/naming.md) | How the code names a condition (`C[content]_F[format]_ENV_DATA_MODEL`) and how that maps to the paper's levels. |
| [`results/`](results/README.md) | Policy records, closed-loop comparisons and context examples. |
| [`scripts/`](docs/setup.md#folders) | Context generators and the observability audit, the text path into each of the six model families, closed-loop runners, information probes, and the planner in the loop. |
| [`docs/setup.md`](docs/setup.md) | What is and is not included, paths, upstream commits and pre-trained weights. |

**Questions:** please open a [GitHub issue](https://github.com/choiszt/context-for-vla/issues).

## 📝 Citation

```bibtex
@misc{liu2026plannertellactionmodel,
  title         = {What Should a Planner Tell an Action Model? An Empirical Study of
                   Context Conditioning in Vision-Language-Action Models},
  author        = {Shuai Liu and Jiawei Gu and Li Siyao and Lingdong Kong and
                   Jingkang Yang and Ziwei Liu},
  year          = {2026},
  eprint        = {2612.23105},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.23105}
}
```

## 📜 License

Code: [Apache-2.0](LICENSE). Parts that derive from other projects keep their own licences ([NOTICE.md](NOTICE.md)).

## 🙏 Acknowledgements

This study builds on [openpi](https://github.com/Physical-Intelligence/openpi) (π<sub>0.5</sub>), [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T), [Hy-Embodied-0.5-VLA](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA), [X-VLA](https://github.com/2toINF/X-VLA), [OpenVLA-OFT](https://github.com/moojink/openvla-oft) and [NEO](https://github.com/EvolvingLMMs-Lab/NEO) for the policies, and on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Mem](https://github.com/libero-mem/libero-mem), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO), [RoboMME](https://github.com/RoboMME/robomme_benchmark), [RoboCasa](https://github.com/robocasa/robocasa) and [robosuite](https://github.com/ARISE-Initiative/robosuite) for the benchmarks. We thank their authors for releasing code, models and benchmarks. The commits we used are listed in [docs/setup.md](docs/setup.md#upstream-code).
