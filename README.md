<h1 align="center">What Should a Planner Tell an Action Model?</h1>

<h3 align="center">An Empirical Study of Context Conditioning in Vision-Language-Action Models</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Paper-soon-8B949E?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper (coming soon)">
  <a href="https://choiszt.github.io/context-for-vla"><img src="https://img.shields.io/badge/Project_Page-1D5FD0?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://github.com/choiszt/context-for-vla/blob/project-page/assets/video/context-for-vla.mp4"><img src="https://img.shields.io/badge/Video-B8452F?style=for-the-badge" alt="Video"></a>
  <img src="https://img.shields.io/badge/Training_Logs-soon-8B949E?style=for-the-badge&logo=weightsandbiases&logoColor=white" alt="Training Logs (coming soon)">
  <img src="https://img.shields.io/badge/Planner_Models-soon-8B949E?style=for-the-badge&logo=huggingface&logoColor=white" alt="Planner Models (coming soon)">
</p>

<p align="center">
  Shuai&nbsp;Liu<sup>1</sup>, Jiawei&nbsp;Gu<sup>2</sup>, Li&nbsp;Siyao<sup>1</sup>, Lingdong&nbsp;Kong<sup>3</sup>, Jingkang&nbsp;Yang<sup>1</sup>, Ziwei&nbsp;Liu<sup>1,✉</sup><br>
  <sup>1</sup>S-Lab,&nbsp;Nanyang&nbsp;Technological&nbsp;University &nbsp; <sup>2</sup>University&nbsp;of&nbsp;Washington &nbsp; <sup>3</sup>National&nbsp;University&nbsp;of&nbsp;Singapore<br>
  <sub>✉ Corresponding author</sub>
</p>

<p align="center">Tell the action model only what it cannot see or infer on its own, keep the text concise,<br>and train the policy on the planner's own text.</p>

<p align="center"><a href="https://github.com/choiszt/context-for-vla/blob/project-page/assets/video/context-for-vla.mp4"><img src="assets/video_poster.jpg" width="100%" alt="One-minute overview video: the setting, the pipeline and the four findings. Click to play."></a></p>

## 💡 The question

In an agentic robotic system, a VLM planner observes the scene and calls a vision-language-action model (VLA) as its actor. Beyond the task instruction, the planner can pass down **context**: what it perceives, what it knows about the objects, what happened earlier, and what to do next. Which of these improves execution, how should the text be written, and how should the policy be trained on it?

We answer with a controlled study. Rule-based generators write each kind of context for every frame from simulator state, stating only what has been observed so far. One policy is post-trained per kind of context from each family's robot-pretrained base, in up to six VLA families (π<sub>0.5</sub>, GR00T N1.6, Hy-VLA, X-VLA, OpenVLA-OFT, NEO-VLA) on LIBERO, RoboMME, RoboCasa365 and LIBERO-Mem. Probes measure how much of the text's action information reaches the action head, and a fine-tuned VLM planner finally replaces the generators in the closed loop.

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

Each text can also be written differently with the content fixed: by **precision** (targets by name, ordinal, quadrant or coordinates), **length** (rewrites two and four times longer, or padding with task-unrelated text) and **structure** (natural language, JSON, code). [docs/examples.md](docs/examples.md) shows the full text of every kind on each benchmark.

## 🔑 Findings

**1. Visible details fail; only unobserved information helps.** Test-time context goes unused, and restating what is already visible adds at most 3.8 points even after training. Large gains come only from hidden history or unresolved next actions (over 50 points), where which field helps depends on the variable each task hides.

> **Rule 1.** Tell the action model what it cannot see or infer, and train it in.

**2. VLAs encode useless text anyway.** Layer-wise probing shows that every family encodes trained context early, and even zero-gain text reaches the action head. It fails to help not because the model ignores it, but because it merely repeats what the camera images already show. Differences across families emerge deeper in the network, where additional action information decoded at the action head correlates positively with policy performance.

> **Rule 2.** Complete the reasoning in the planner; pass explicit action guidance rather than raw memory.

**3. Redundant context is not free.** Longer rewrites (2–4×), alternative formats, and data scaling cannot replace missing information. Yet policies bind tightly to every text seen during training, so removing or reformatting even zero-gain context causes steep drops.

> **Rule 3.** Write short, plain text and drop zero-gain fields; redundant context is a net liability.

**4. VLAs must be trained on planner outputs.** Real VLM planners grow more error-prone as outputs become finer and include more fields, causing ground-truth-trained VLAs to fall below instruction-only baselines. Training the VLA on the planner's own sequential outputs flips this into large closed-loop gains across both 9B and 27B scales (up to +34.9 points).

> **Rule 4.** Train the policy on the planner's own text, not on ground truth.

## 📊 Results

### Which context helps

<p align="center"><img src="assets/main_results.png" width="100%" alt="Main results: for each benchmark and model family, the success of the instruction-only policy and the gain in points of a policy post-trained with one kind of context. L1 Perception and L2 Knowledge stay near zero on all three benchmarks; L3 Memory and L4 Prediction add up to 54.3 points on RoboMME and up to 19.1 on RoboCasa365. The numbers follow as text below."></p>

**Instr.**: success (%) of the instruction-only policy. Every other number is the change in success, in points, of a policy post-trained and evaluated with that one kind of context, against the instruction-only policy of the same family. Shading marks changes of 1–2×, 2–5× and ≥5× the benchmark's largest seed standard deviation (green: gain, red: loss).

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

Bold: at least twice the benchmark's largest seed standard deviation.

</details>

Each policy is trained once and evaluated on 800 episodes on LIBERO and RoboMME and 640 on RoboCasa365. LIBERO is fully observable, RoboMME hides past events, and RoboCasa365 has 32 composite kitchen tasks.

**The text has to be trained in.** Giving the same texts to an instruction-only policy at test time raises success by at most 3.1 points, and *L4 Displacement* lowers five of six families on LIBERO by up to 10.9 points.

<p align="center"><img src="assets/testtime_vs_trained.png" width="100%" alt="Six panels: success gain over the instruction-only baseline when the context is added at test time (hollow markers, near zero or negative) and when it is trained in (filled markers, up to 57 points)."></p>

### Closing the loop with a VLM planner

| System | π<sub>0.5</sub> | Δ | GR00T | Δ |
|---|:---:|:---:|:---:|:---:|
| Instruction-only policy | 17.1 |  | 9.7 |  |
| + Qwen3.5-9B, trained on ground truth | 15.4 | −1.7 | 1.4 | −8.3 |
| + Qwen3.5-9B, trained on its text | 52.0 | +34.9 | 25.1 | +15.4 |
| + Qwen3.5-27B, trained on its text | 50.0 | +34.3 | 29.4 | +20.9 |

Seven RoboMME tasks, 350 paired episodes per row; Δ is the change over the instruction-only policy of the same batch. A policy trained on ground-truth text falls below the instruction-only policy once a real planner writes the text; training it on the planner's own text turns the loss into gains of +15.4 to +34.9 points.

<details>
<summary>More closed-loop settings: the next step only on RoboMME, and LIBERO-Plus</summary>

**RoboMME, next step only**

| System | π<sub>0.5</sub> | Δ | GR00T | Δ |
|---|:---:|:---:|:---:|:---:|
| Instruction-only policy | 16.3 |  | 8.3 |  |
| + Qwen3.5-9B | 32.9 | +16.6 | 28.9 | +20.6 |
| + Qwen3.5-27B | 25.4 | +9.1 | 24.9 | +16.6 |
| + ground-truth next step | 45.7 | +29.4 | 46.9 | +38.6 |

**LIBERO-Plus, status text**

| System | π<sub>0.5</sub> | Δ | GR00T | Δ |
|---|:---:|:---:|:---:|:---:|
| Instruction-only policy | 83.3 |  | 70.5 |  |
| + Qwen3.5-9B | 98.7 | +15.4 | 82.1 | +11.6 |
| + Qwen3.5-27B | 100.0 | +16.7 | 91.0 | +20.5 |

350 paired episodes per row on RoboMME; 78 instruction-rephrasing cases on LIBERO-Plus. These rows use policies trained on ground-truth text.

</details>

## 📦 Results, logs and models

- **Reported policies**: [results/policies.csv](results/policies.csv) has one row for each of the 453 policies reported in the paper: benchmark, model family, context, prompt tokens, success rate, and gain over the instruction-only policy.
- **Context examples**: [docs/examples.md](docs/examples.md) and [results/context_examples.json](results/context_examples.json) hold the exact text of every kind of context, with token counts and the format variants.
- **Training logs**: the loss curves of the same policies will be opened as a Weights & Biases project.
- **Planner models**: the fine-tuned Qwen3.5 planners will be released on Hugging Face.

## 🧭 Pointers

| Where | What is there |
|---|---|
| [`docs/code-map.md`](docs/code-map.md) | **Start here.** The pipeline from simulator state to text to policy, with the file behind each step. |
| [`docs/examples.md`](docs/examples.md) | Every kind of context on each benchmark: full text, token count, format variants. |
| [`docs/naming.md`](docs/naming.md) | How the code names a condition (`C[content]_F[format]_ENV_DATA_MODEL`) and how that maps to the paper's levels. |
| [`results/`](results/README.md) | The reported policies, one row each, and the context examples as data. |
| [`scripts/`](docs/setup.md#folders) | Context generators and the observability audit, the text path into each of the six model families, closed-loop runners, information probes, and the planner in the loop. |
| [`docs/setup.md`](docs/setup.md) | What is and is not included, paths, upstream commits and pre-trained weights. |

This is the research code as it was run for the paper, not a packaged library.

**Questions:** please open a [GitHub issue](https://github.com/choiszt/context-for-vla/issues).

## 📝 Citation

```bibtex
@article{liu2026planner,
  title   = {What Should a Planner Tell an Action Model? An Empirical Study of
             Context Conditioning in Vision-Language-Action Models},
  author  = {Liu, Shuai and Gu, Jiawei and Siyao, Li and Kong, Lingdong and
             Yang, Jingkang and Liu, Ziwei},
  year    = {2026}
}
```

## 📜 License

Code: [Apache-2.0](LICENSE). Parts that derive from other projects keep their own licences ([NOTICE.md](NOTICE.md)).

## 🙏 Acknowledgements

This study builds on [openpi](https://github.com/Physical-Intelligence/openpi) (π<sub>0.5</sub>), [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T), [Hy-Embodied-0.5-VLA](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA), [X-VLA](https://github.com/2toINF/X-VLA), [OpenVLA-OFT](https://github.com/moojink/openvla-oft) and [NEO](https://github.com/EvolvingLMMs-Lab/NEO) for the policies, and on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Mem](https://github.com/libero-mem/libero-mem), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO), [RoboMME](https://github.com/RoboMME/robomme_benchmark), [RoboCasa](https://github.com/robocasa/robocasa) and [robosuite](https://github.com/ARISE-Initiative/robosuite) for the benchmarks. We thank their authors for releasing code, models and benchmarks. The commits we used are listed in [docs/setup.md](docs/setup.md#upstream-code).
