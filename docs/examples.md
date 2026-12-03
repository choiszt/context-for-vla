# Example context texts

The texts a policy reads, taken at one moment of one episode per benchmark. Each row is one kind of context; the policy sees the instruction followed by that text. Token counts are prompt tokens of π0.5 (instruction plus context). The same data is in [results/context_examples.json](../results/context_examples.json).

## The kinds of context

| Level | Kind | What it states | Example |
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

## LIBERO

Instruction: `pick up the black bowl on the cookie box and place it on the plate`

| Kind of context | Text added to the instruction | Prompt tokens |
|---|---|---|
| Instruction only | (none) | 15 |
| Appearance | `Objects: a white and black bowl; a white and red plate.` | 30 |
| State, layout, robot | `layout: the black bowl is right of the plate`<br>`robot: the gripper is closed, holding the black bowl` | 39 |
| Object properties | `Properties: the bowl can hold food, can be filled and emptied; the plate holds food for eating, can be loaded and emptied.` | 43 |
| Past actions | `progress: picked up the black bowl`<br>`memory: none` | 27 |
| Past observations | `Past: the black bowl was at <188, 118>.` | 33 |
| Next step | `Current step: place the black bowl on the plate.` | 27 |
| Remaining steps | `Remaining plan: the black bowl on the plate.` | 26 |
| Motion direction | `action: move to the plate: left, down` | 26 |
| Displacement | `action: move to the plate: 13 cm left, 6 cm down` | 33 |

## LIBERO-Mem

Instruction: `pick up the bowl and place it back on the plate`

| Kind of context | Text added to the instruction | Prompt tokens |
|---|---|---|
| Instruction only | (none) | 11 |
| Past actions | `progress: picked up the bowl 1 time` | 21 |
| Past observations | `memory: the bowl came from the plate now at <170, 133>` | 32 |
| Past actions and observations | `progress: picked up the bowl 1 time`<br>`memory: the bowl came from the plate now at <170, 133>` | 42 |

## RoboMME

Instruction: `first press both buttons on the table, then pick up the container hiding the blue cube, finally pick up another container hiding the green cube`

| Kind of context | Text added to the instruction | Prompt tokens |
|---|---|---|
| Instruction only | (none) | 27 |
| Appearance | `objects: two white and gray buttons; three white containers; a blue cube; a green cube; a red cube` | 51 |
| State, layout, robot | `status: the button at <63, 105> is not pressed; the button at <65, 146> is not pressed; the containers at <93, 92>, <95, 130> and <90, 166> are on the table`<br>`layout: the buttons are at <63, 105> and <65, 146>; the containers are at <93, 92>, <95, 130> and <90, 166>`<br>`robot: the gripper is open; the gripper is at x=0.55, y=0.12, z=0.19 m` | 188 |
| Object properties | `properties: the button is a pressable mechanical control that can be pressed to trigger an action; the container is a hollow vessel that can hold or cover objects; the cube is a rigid solid block that can be grasped and stacked` | 73 |
| Past actions | `progress: pressed 2 buttons` | 34 |
| Past observations | `memory: the blue cube was hidden under the container now at <90, 166>; the green cube was hidden under the container now at <93, 92>; the red cube was hidden under the container now at <95, 130>` | 86 |
| Next step | `subgoal: pick up the container that hides the blue cube` | 40 |
| Remaining steps | `next: put down the container, then pick up the container that hides the green cube` | 45 |
| Motion direction | `motion: move above it, then lower the gripper` | 39 |
| Displacement | `displacement: move 4 cm forward and 14 cm down` | 41 |

## RoboCasa365

Instruction: `Pick up the kebab skewer and baguette bread, and place them inside the toaster oven. Close the toaster oven door and start by setting the timer.`

| Kind of context | Text added to the instruction | Prompt tokens |
|---|---|---|
| Instruction only | (none) | 30 |
| Appearance | `Objects: the white plate; the red and green kebab skewer; the brown and yellow baguette; the beige toaster oven.` | 55 |
| State, layout, robot | `status: the toaster oven door is closed; the toaster oven rack is in; the toaster oven is off`<br>`layout: the plate is on the counter, at the bottom left`<br>`robot: the gripper is open` | 74 |
| Object properties | `Object properties: the plate is washable and microwavable; the kebab skewer is not washable and microwavable; the baguette is not washable and not microwavable.` | 65 |
| Past actions | `progress: slid toaster oven rack out; put baguette in toaster oven; put kebab skewer in toaster oven; slid toaster oven rack in; closed toaster oven` | 62 |
| Past observations | `memory: kebab skewer in toaster oven (closed); baguette in toaster oven (closed)` | 49 |
| Next step | `subtask: set the toaster oven timer` | 39 |
| Remaining steps | `remaining plan: start the toaster oven by setting the timer` | 42 |
| Motion direction | `displacement: move forward, right and down` | 39 |
| Displacement | `displacement: move 20 cm forward, 15 cm right and 15 cm down` | 51 |

## Writing formats of one text (RoboMME)

The same facts written in different ways. The lengthened versions are not reproduced here; their token counts are the measured ones.

| Format | Text | Prompt tokens |
|---|---|---|
| Memory text, default | `progress: pressed 2 buttons`<br>`memory: the blue cube was hidden under the container now at <90, 166>; the green cube was hidden under the container now at <93, 92>; the red cube was hidden under the container now at <95, 130>` | 93 |
| Memory text, ×2 | (not reproduced) | 160 |
| Memory text, ×4 | (not reproduced) | 257 |
| Memory text, padded | `progress: pressed 2 buttons`<br>`memory: the blue cube was hidden under the container now at <90, 166>; the green cube was hidden under the container now at <93, 92>; the red cube was hidden under the container now at <95, 130> ; the robot model is the panda with a wrist camera from the maniskill library; the episode is part of the robomme benchmark; the camera images are sharp and free of blur; the scene contains no liquids; the robot arm is mounted at a fixed height; the simulator advances in small fixed steps; [...] the table is a static object; the physics engine of the simulator is sapien; the objects do not deform when touched; the objects in the scene are simulated as rigid bodies; the table stands on a large flat ground plane; the scene is simulated with the maniskill framework; the simulator advances in small fixed steps; [...] gravity pulls loose objects toward the ground; the gripper fingers are rigid links; the arm is a` | 1009 |
| Memory text, JSON | `{"progress":"pressed 2 buttons","memory":"the blue cube was hidden under the container now at <90, 166>; the green cube was hidden under the container now at <93, 92>; the red cube was hidden under the container now at <95, 130>"}` | 95 |
| Memory text, code | `(:progress "pressed 2 buttons") (:memory "the blue cube was hidden under the container now at <90, 166>; the green cube was hidden under the container now at <93, 92>; the red cube was hidden under the container now at <95, 130>")` | 95 |
| Next step, by name | `subgoal: pick up the container that hides the blue cube` | 40 |
| Next step, by ordinal | `subgoal: pick up the container 3rd from the left that hides the blue cube` | 46 |
| Next step, by coordinates | `subgoal: pick up the container at <90, 166> that hides the blue cube` | 50 |

## LIBERO status text

The full prompt in natural language and as code, per task suite.

| Suite | Format | Prompt | Prompt tokens |
|---|---|---|---|
| LIBERO-Spatial | Natural language | `pick up the black bowl between the plate and the ramekin and place it on the plate. Scene: the black bowl is above the plate. Progress: done - none; remaining - the black bowl on the plate. Holding: nothing.` | 48 |
| LIBERO-Spatial | Code style | `(:instruction (:init (On akita_black_bowl_1 main_table_between_plate_ramekin_region)) (:goal (And (On akita_black_bowl_1 plate_1)))) (:scene (Above akita_black_bowl_1 plate_1)) (:progress (:done) (:remaining (On akita_black_bowl_1 plate_1))) (:holding)` | 85 |
| LIBERO-Goal | Natural language | `open the middle drawer of the cabinet. Scene: the middle drawer is partly open. Progress: done - none; remaining - open the middle drawer. Holding: nothing.` | 34 |
| LIBERO-Goal | Code style | `(:instruction (:init) (:goal (And (Open wooden_cabinet_1_middle_region)))) (:scene (PartlyOpen wooden_cabinet_1_middle_region)) (:progress (:done) (:remaining (Open wooden_cabinet_1_middle_region))) (:holding)` | 58 |
| LIBERO-Long | Natural language | `pick up the book and place it in the back compartment of the caddy. Scene: the book is above the back compartment of the caddy. Progress: done - none; remaining - the book in the back compartment of the caddy. Holding: the book.` | 51 |
| LIBERO-Long | Code style | `(:instruction (:init) (:goal (And (In black_book_1 desk_caddy_1_back_contain_region)))) (:scene (Above black_book_1 desk_caddy_1_back_contain_region)) (:progress (:done) (:remaining (In black_book_1 desk_caddy_1_back_contain_region))) (:holding black_book_1)` | 86 |
