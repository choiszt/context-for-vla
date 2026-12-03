# Names used in the code

The paper describes a context by where its information comes from: four levels (L1 Perception, L2 Knowledge,
L3 Memory, L4 Prediction) and the kinds of text within them. The code names a training condition by a compact
code instead. This page explains the code and lists every code that appears in
[results/policies.csv](../results/policies.csv), as recorded with each training run, next to the paper's wording.

## How a name is built

```
C[content]_F[format]_ENV_DATA_MODEL[+factor]-sSEED        e.g.  C[0,5,6,7]_F[P2,L4]_MME_100_Pi05-s0
```

**`C[...]`: what the text states**, as a list of content numbers. `0` is the task instruction and is always there.

| No. | Content | In the paper |
|---|---|---|
| 0 | task instruction | the instruction every policy reads |
| 1 | the step to carry out | L4 Prediction, next step |
| 2 | the steps that remain | L4 Prediction, remaining steps |
| 3 | direction of the next movement | L4 Prediction, motion direction (RoboMME) |
| 4 | displacement to the next target | L4 Prediction, displacement; written as directions (`F[P1]`) it is the motion-direction text on LIBERO and RoboCasa365 |
| 5 | progress so far | L3 Memory, past actions |
| 6 | facts observed earlier | L3 Memory, past observations |
| 7 | what the opening demonstration showed (RoboMME tasks that start with one) | L3 Memory, demonstration; on RoboMME it is part of the past-observations text (`C[0,6,7]`) |
| 8 | what objects look like | L1 Perception, appearance |
| 9 | properties of object categories | L2 Knowledge, object properties |
| 10 | object state | L1 Perception, object state |
| 11 | where things are | L1 Perception, spatial layout |
| 12 | the robot's own state | L1 Perception, robot state |

**`F[...]`: how it is written.** An axis that is not named takes its default.

- Precision `P`: `P0` refers to things by name or description, `P1` adds directions, regions or ordinals
  (`P1·ord`), `P2` adds coordinates (`P2·cm`: displacement in centimetres).
- Structure `S`: natural sentences by default, `S1j` JSON, `S1c` code. The code also has `S1` and `S1b`
  (key-value forms), which the reported results do not use.
- Length `L`: `L2` and `L4` are the same facts rewritten to about two and four times the tokens, `Lpad` adds
  unrelated true facts. For the appearance text the `L` tag names the level of detail instead.
- `@25%`, `@50%`, ...: the share of the facts kept while the text length stays fixed. The NEO-VLA runs spell
  two tags in plain ASCII: `at25pct` for `@25%` and `P1ord` for `P1·ord`.

**The rest of the name.** `ENV` is `LIB` (LIBERO), `LMEM` (LIBERO-Mem), `MME` (RoboMME) or `CASA` (RoboCasa365).
`DATA` is the share of the demonstrations in percent. `MODEL` is `Pi05`, `Gr00t`, `Hy`, `Xvla`, `Oft` or `Neo`.
Factors seen in the run names: `+dyn` (the recipe that saves checkpoints densely), `+blind` (trained without images),
`+cap1032` / `+cap1048` (a raised text-token limit), `+w9bfr` (trained on text written by the 9B planner).
`-s0` is the training seed. `scripts/naming/condition_names.py` builds and parses condition names; its display
forms of a few tags differ from the ones recorded with the runs.

## Every code in the results, with the paper's wording

| Benchmark | Condition code | Level | Kind of context | Text |
|---|---|---|---|---|
| LIBERO | `C[0]` | Instruction only | Instruction only | instruction only |
| LIBERO | `C[0]_F[S1c]` | Instruction only |  | instruction only, code |
| LIBERO | `C[0]_F[S1j]` | Instruction only |  | instruction only, JSON |
| LIBERO | `C[0,1]_F[P0]` | L4 Prediction | Next step | next step |
| LIBERO | `C[0,2]` | L4 Prediction | Remaining steps | remaining steps |
| LIBERO | `C[0,4]_F[P1]` | L4 Prediction | Motion direction | displacement, directions |
| LIBERO | `C[0,4]_F[P2·cm]` | L4 Prediction | Displacement | displacement, cm |
| LIBERO | `C[0,5]` | L3 Memory | Past actions | past actions |
| LIBERO | `C[0,6]_F[P2]` | L3 Memory | Past observations | past observations, coordinates |
| LIBERO | `C[0,8]_F[L2]` | L1 Perception | Appearance | appearance text, colour |
| LIBERO | `C[0,9]` | L2 Knowledge | Object properties | object properties |
| LIBERO | `C[0,10,11,12]` | L1 Perception | State, layout, robot | perception text (state, layout, robot) |
| LIBERO | `C[0,2,5,10,11,12]` | L1+L3+L4 |  | status text |
| LIBERO | `C[0,2,5,10,11,12]_F[S1c]` | L1+L3+L4 |  | status text, code |
| LIBERO | `C[0,2,5,10,11,12]_F[S1j]` | L1+L3+L4 |  | status text, JSON |
| LIBERO-Mem | `C[0]` | Instruction only | Instruction only | instruction only |
| LIBERO-Mem | `C[0,5,6]_F[P2]` | L3 Memory | Past actions and observations | memory text |
| RoboMME | `C[0]` | Instruction only | Instruction only | instruction only |
| RoboMME | `C[0,1]_F[P0]` | L4 Prediction | Next step | next step, names |
| RoboMME | `C[0,1]_F[P1ord]` | L4 Prediction |  | next step, ordinals |
| RoboMME | `C[0,1]_F[P1·ord]` | L4 Prediction |  | next step, ordinals |
| RoboMME | `C[0,1]_F[P2]` | L4 Prediction |  | next step, coordinates |
| RoboMME | `C[0,2]` | L4 Prediction | Remaining steps | remaining steps |
| RoboMME | `C[0,3]` | L4 Prediction | Motion direction | next movement: direction |
| RoboMME | `C[0,4]_F[P2·cm]` | L4 Prediction | Displacement | displacement, cm |
| RoboMME | `C[0,5]` | L3 Memory | Past actions | past actions |
| RoboMME | `C[0,8]_F[L2]` | L1 Perception | Appearance | appearance text, colour |
| RoboMME | `C[0,9]` | L2 Knowledge | Object properties | object properties |
| RoboMME | `C[0,6,7]_F[P2]` | L3 Memory | Past observations | past observations, coordinates |
| RoboMME | `C[0,5,6,7]_F[P2,L2]` | L3 Memory |  | memory text, rewritten ×2 |
| RoboMME | `C[0,5,6,7]_F[P2,L4]` | L3 Memory |  | memory text, rewritten ×4 |
| RoboMME | `C[0,5,6,7]_F[P2,Lpad]` | L3 Memory |  | memory text, padded |
| RoboMME | `C[0,5,6,7]_F[P2,S1c]` | L3 Memory |  | memory text (past actions + past observations), coordinates, code |
| RoboMME | `C[0,5,6,7]_F[P2,S1j]` | L3 Memory |  | memory text (past actions + past observations), coordinates, JSON |
| RoboMME | `C[0,5,6,7]_F[P2]` | L3 Memory |  | memory text |
| RoboMME | `C[0,5,6,7]_F[P2]@0%` | L3 Memory |  | memory text, 0 % of the facts |
| RoboMME | `C[0,5,6,7]_F[P2]@100%` | L3 Memory |  | memory text, 100 % of the facts (fixed length) |
| RoboMME | `C[0,5,6,7]_F[P2]@25%` | L3 Memory |  | memory text, 25 % of the facts |
| RoboMME | `C[0,5,6,7]_F[P2]@50%` | L3 Memory |  | memory text, 50 % of the facts |
| RoboMME | `C[0,5,6,7]_F[P2]at0pct` | L3 Memory |  | memory text, 0 % of the facts |
| RoboMME | `C[0,5,6,7]_F[P2]at100pct` | L3 Memory |  | memory text, 100 % of the facts (fixed length) |
| RoboMME | `C[0,5,6,7]_F[P2]at25pct` | L3 Memory |  | memory text, 25 % of the facts |
| RoboMME | `C[0,5,6,7]_F[P2]at50pct` | L3 Memory |  | memory text, 50 % of the facts |
| RoboMME | `C[0,1,5,6,7]_F[P2]` | L3+L4 |  | next step + memory text |
| RoboMME | `C[0,10,11,12]_F[P2]` | L1 Perception | State, layout, robot | perception text, coordinates |
| RoboMME | `C[0,1,2,3,4,5,6,7]_F[P2]` | L3+L4 |  | all memory and prediction content |
| RoboMME | `C[0,1,2,3,4,5,6,7,10,11,12]_F[P2]` | L1+L3+L4 |  | full text (perception, memory, prediction), coordinates |
| RoboCasa365 | `C[0]` | Instruction only | Instruction only | instruction only |
| RoboCasa365 | `C[0,1]` | L4 Prediction | Next step | next step |
| RoboCasa365 | `C[0,2]` | L4 Prediction | Remaining steps | remaining steps |
| RoboCasa365 | `C[0,4]_F[P1]` | L4 Prediction | Motion direction | displacement, directions |
| RoboCasa365 | `C[0,4]_F[P2·cm]` | L4 Prediction | Displacement | displacement, cm |
| RoboCasa365 | `C[0,5]` | L3 Memory | Past actions | past actions |
| RoboCasa365 | `C[0,6]_F[P0]` | L3 Memory | Past observations | past observations |
| RoboCasa365 | `C[0,8]_F[L2]` | L1 Perception | Appearance | appearance text, colour |
| RoboCasa365 | `C[0,9]` | L2 Knowledge | Object properties | knowledge text |
| RoboCasa365 | `C[0,10,11,12]` | L1 Perception | State, layout, robot | perception text |
