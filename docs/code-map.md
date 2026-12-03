# Code map

The files that implement the method, by pipeline step. Paths are those of our working tree, so some directories carry the name of the experiment round that introduced them. The repository holds more scripts than are listed here (checks, analyses, variants); these are the ones to read first.

Pipeline: simulator state → text generator → observability audit → text released with the demonstrations → training of a VLA family with the text in its prompt → closed-loop evaluation with the same kind of text → information read-outs. The planner replaces the simulator state with a VLM that writes the text from images.

## Condition names

| File | What it does |
|---|---|
| [`scripts/naming/condition_names.py`](../scripts/naming/condition_names.py) | Single source of truth for condition names (content x format naming). |

## Text generators: from simulator state to the context text

| File | What it does |
|---|---|
| [`scripts/ladder_text.py`](../scripts/ladder_text.py) | Nested text-condition ladder shared by corpus packing and rollout evaluation. |
| [`scripts/libero_conditions.py`](../scripts/libero_conditions.py) | Current-state oracle conditions and bookkeeping, compatible with Python 3.8. No reward, goal predicate, demonstration action, or future state is read here. |
| [`scripts/liberomem/lmem_common.py`](../scripts/liberomem/lmem_common.py) | Shared paths, task table and environment construction for LIBERO-Mem (Context-for-VLA). |
| [`scripts/liberomem/lmem_state.py`](../scripts/liberomem/lmem_state.py) | LIBERO-Mem frame records (Context-for-VLA): the one code path that feeds lmem_text, offline (a corpus builder: the raw demos replayed) and online (the evaluation runner). |
| [`scripts/liberomem/lmem_text.py`](../scripts/liberomem/lmem_text.py) | LIBERO-Mem texts (Context-for-VLA): pure renderers over the lmem_state frame records of one episode, offline (release builder, audits) and online (evaluation runner) through the same Memory.update() / Memory.texts() calls, once per frame in order. |
| [`scripts/posttrain_context.py`](../scripts/posttrain_context.py) | Versioned current-state oracle, shared by annotation and rollout evaluation. |
| [`scripts/w1/robocasa_context.py`](../scripts/w1/robocasa_context.py) | Causal progress/memory context for RoboCasa365 (Context-for-VLA). |
| [`scripts/w1/robomme_context.py`](../scripts/w1/robomme_context.py) | Context generator for RoboMME: `progress` and `memory` fields (Context-for-VLA). |
| [`scripts/w7/w7_spatial.py`](../scripts/w7/w7_spatial.py) | Frame records from the RoboMME simulator (Context-for-VLA): the one code path that feeds w7_text's SP-1 / PL-1 renderers, offline (the release demos replayed with obs_mode 'state') and online (the eval runner through the evaluation overlay of robomme_context.py). frame_record(ctx, info) takes a ... |
| [`scripts/w7/w7_text.py`](../scripts/w7/w7_text.py) | RoboMME texts (Context-for-VLA): pure renderers. |
| [`scripts/w8/libero/ladder_text_objinfo.py`](../scripts/w8/libero/ladder_text_objinfo.py) | LIBERO object-information texts C[0,8]_F[L2 / L3 / L4]: what the task objects are, how they look, how they lie (Context-for-VLA). |
| [`scripts/w8/libero/ladder_text_stepplan.py`](../scripts/w8/libero/ladder_text_stepplan.py) | LIBERO current-step and remaining-plan texts: C[0,1]_F[P0] and C[0,2] (Context-for-VLA). |
| [`scripts/w8/libero/libero_appearance.json`](../scripts/w8/libero/libero_appearance.json) | Appearance labels of the LIBERO assets, read by the appearance text. |
| [`scripts/w8/libero/objinfo_tasks.py`](../scripts/w8/libero/objinfo_tasks.py) | Task objects of the LIBERO object-information texts C[0,8]_F[L2 / L3 / L4] (Context-for-VLA). |
| [`scripts/w8/libero/w8_libero_motion.py`](../scripts/w8/libero/w8_libero_motion.py) | C3 motion for LIBERO: one state-based rule function for the training text (release builder, from the replayed frame records) and the evaluation text (the LIBERO eval overlay, from the live frame) -- Context-for-VLA. |
| [`scripts/w8/libero/w8_libero_obs.py`](../scripts/w8/libero/w8_libero_obs.py) | Observed annotations for the LIBERO ladder texts L4 / L5 / UPM / A1-A3 (ladder v5; Context-for-VLA). |
| [`scripts/w8/libero/w8_libero_state.py`](../scripts/w8/libero/w8_libero_state.py) | LIBERO frame records (Context-for-VLA): the one code path that feeds w8_libero_text, offline (the corpus demos replayed exactly as the corpus generator made them) and online (the LIBERO eval runner overlay, at chunk starts). |
| [`scripts/w8/libero/w8_libero_text.py`](../scripts/w8/libero/w8_libero_text.py) | LIBERO texts (Context-for-VLA): pure renderers of one w8_libero_state frame record (offline replay and online eval share them). |
| [`scripts/w8/robocasa/c4c10_anchor_inventory.py`](../scripts/w8/robocasa/c4c10_anchor_inventory.py) | Audit-only fixture topology and current selected-target geometry. |
| [`scripts/w8/robocasa/c4c10_metric_anchors_v1.py`](../scripts/w8/robocasa/c4c10_metric_anchors_v1.py) | Candidate fixture interaction-point rules. |
| [`scripts/w8/robocasa/c4c10_metric_anchors_v2.py`](../scripts/w8/robocasa/c4c10_metric_anchors_v2.py) | Source-pinned semantic interaction points, with explicit unresolved cases. |
| [`scripts/w8/robocasa/c8c9-category-properties.json`](../scripts/w8/robocasa/c8c9-category-properties.json) | Properties of RoboCasa365 object categories, read by the object-property text. |
| [`scripts/w8/robocasa/c8c9_appearance_v3.py`](../scripts/w8/robocasa/c8c9_appearance_v3.py) | Candidate C8 formatting and causal state; not a released condition. |
| [`scripts/w8/robocasa/c8c9_fixture_identity_v1.py`](../scripts/w8/robocasa/c8c9_fixture_identity_v1.py) | C8 fixture identity from actual authored visual assets; no simulator dynamics. |
| [`scripts/w8/robocasa/robocasa_c4c10_displacement_v1.py`](../scripts/w8/robocasa/robocasa_c4c10_displacement_v1.py) | Unreleased C4 adapter for the pinned causal-target-v2 interface. |
| [`scripts/w8/robocasa/robocasa_c4c10_displacement_v4.py`](../scripts/w8/robocasa/robocasa_c4c10_displacement_v4.py) | RoboCasa365 displacement C[0,4]_F[P2·cm]: adds source-pinned, unique fixture metric points. |
| [`scripts/w8/robocasa/robocasa_c4c10_v1.py`](../scripts/w8/robocasa/robocasa_c4c10_v1.py) | RoboCasa365 observable displacement (C4) and state, location and robot text (C10--C12). |
| [`scripts/w8/robocasa/robocasa_c8c9_v1.py`](../scripts/w8/robocasa/robocasa_c8c9_v1.py) | RoboCasa365 C9: category-derived properties of observed task objects. |
| [`scripts/w8/robocasa/robocasa_causal_target_v2.py`](../scripts/w8/robocasa/robocasa_causal_target_v2.py) | Unreleased C1 target selector. |
| [`scripts/w8/robocasa/robocasa_context_v23.py`](../scripts/w8/robocasa/robocasa_context_v23.py) | Causal progress/memory context for RoboCasa365 (Context-for-VLA). |
| [`scripts/w8/robocasa/robocasa_context_v24.py`](../scripts/w8/robocasa/robocasa_context_v24.py) | Observable C5/C6 adapter over the frozen v2.3 detector and text formats. |
| [`scripts/w8/robocasa/robocasa_content_context_v1.py`](../scripts/w8/robocasa/robocasa_content_context_v1.py) | Unreleased C2 runner adapter. |
| [`scripts/w8/robocasa/robocasa_plan_v1.py`](../scripts/w8/robocasa/robocasa_plan_v1.py) | RoboCasa365 remaining-steps text C[0,2]: a causal adapter over the per-step ground truth. |
| [`scripts/w8/robocasa/robocasa_steps.py`](../scripts/w8/robocasa/robocasa_steps.py) | Per-step ground truth of the 32 RoboCasa365 composite tasks (Context-for-VLA). |
| [`scripts/w8/robocasa/robocasa_subtask_context_v2.py`](../scripts/w8/robocasa/robocasa_subtask_context_v2.py) | Unreleased C1 runner entrypoint. |
| [`scripts/w8/robocasa/robocasa_subtask_v2.py`](../scripts/w8/robocasa/robocasa_subtask_v2.py) | RoboCasa365 next step C[0,1]: official skill vocabulary and wording with causal boundaries. |
| [`scripts/w8/robocasa/w8rc_state.py`](../scripts/w8/robocasa/w8rc_state.py) | RoboCasa365 per-frame state records (Context-for-VLA). |
| [`scripts/w8/robocasa/w8rc_text.py`](../scripts/w8/robocasa/w8rc_text.py) | RoboCasa365 current-state texts (Context-for-VLA): pure renderers, standard library only. |
| [`scripts/w8/w8_labels.py`](../scripts/w8/w8_labels.py) | Labels of a RoboMME episode prefix, with the source frame of every field (Context-for-VLA). |
| [`scripts/w8/w8_motion.py`](../scripts/w8/w8_motion.py) | C3 motion for RoboMME, v2: a state machine that follows the scripted planner the demonstrations were made with (Context-for-VLA). |
| [`scripts/w8/w8_state.py`](../scripts/w8/w8_state.py) | Per-frame state records from the RoboMME simulator (Context-for-VLA). |
| [`scripts/w8/w8_text.py`](../scripts/w8/w8_text.py) | RoboMME texts (Context-for-VLA): pure renderers. |

## Writing-format variants: precision, structure, length

| File | What it does |
|---|---|
| [`scripts/caption_api/capapi_core.py`](../scripts/caption_api/capapi_core.py) | LLM rewrites of the caption templates: templates, prompts, checks (Context-for-VLA). |
| [`scripts/caption_api/capapi_expand.py`](../scripts/caption_api/capapi_expand.py) | Apply the lookup tables of the rewriting LLM to generator text (training sidecars and evaluation). expand_line(env, key, value, table, variant) -> rewritten line value, or None if a unit has no rewrite expand_prompt(env, prompt, table, variant, keys=None) -> the prompt with every (or the given) ... |
| [`scripts/caption_gen/caption_slots.py`](../scripts/caption_gen/caption_slots.py) | Slot templates for "same facts, longer text" rewrites of the VLA context text (Context-for-VLA). |
| [`scripts/liberomem/lmem_text_len.py`](../scripts/liberomem/lmem_text_len.py) | LIBERO-Mem length conditions (Context-for-VLA). |
| [`scripts/p1q/p1q_text.py`](../scripts/p1q/p1q_text.py) | C[0,5,6,7]_F[P1·2x2] for RoboMME (Context-for-VLA): the default progress + memory text C[0,5,6,7]_F[P2] (W1 I+PM) with the memory's object positions written as 2x2 image quadrants, i.e. the memory line of C[0,6,7]_F[P1·2x2] (w7 I+M-g2) next to the I+PM progress line. |
| [`scripts/s1j/robomme_s1j.py`](../scripts/s1j/robomme_s1j.py) | RoboMME progress + memory written as compact JSON: C[0,5,6,7]_F[P2,S1j] (Context-for-VLA). |
| [`scripts/s2/s2_padding.py`](../scripts/s2/s2_padding.py) | S2 padding probes: add tokens, not information, at test time (Context-for-VLA). |
| [`scripts/w8/libero/ladder_text_formats.py`](../scripts/w8/libero/ladder_text_formats.py) | LIBERO ladder texts in two more formats: S1j (compact JSON) and S1b (BDDL-style predicates) (Context-for-VLA). |
| [`scripts/w8/robocasa/c4c10-length-l4-table-v1.json`](../scripts/w8/robocasa/c4c10-length-l4-table-v1.json) | Lookup table of the lengthened RoboCasa365 text (rewritten templates; values are filled back by code). |
| [`scripts/w8/robocasa/c4c10_length_text_v1.py`](../scripts/w8/robocasa/c4c10_length_text_v1.py) | Pure, reversible presentation of the already published displacement text. |
| [`scripts/w8/robocasa/robocasa_c4c10_length_l4_v1.py`](../scripts/w8/robocasa/robocasa_c4c10_length_l4_v1.py) | New L4 presentation adapter over the immutable accepted C4 observer. |

## Observability audit: a text may only state what has been observed

| File | What it does |
|---|---|
| [`scripts/audit/observability_audit.py`](../scripts/audit/observability_audit.py) | Observability audit of the Context-for-VLA text generators. |
| [`scripts/liberomem/lmem_audit.py`](../scripts/liberomem/lmem_audit.py) | Observability audit of the LIBERO-Mem texts (Context-for-VLA). |
| [`scripts/w1/robocasa_replay.py`](../scripts/w1/robocasa_replay.py) | Replay RoboCasa365 target demos through robocasa_context (sim venv; CPU; no rendering). |
| [`scripts/w8/libero/w8_libero_audit.py`](../scripts/w8/libero/w8_libero_audit.py) | Online-vs-offline audit of the w8 LIBERO texts (Context-for-VLA). |
| [`scripts/w8/libero/w8_libero_labels.py`](../scripts/w8/libero/w8_libero_labels.py) | Labels of a LIBERO episode prefix, with the source frame of every field (Context-for-VLA). |
| [`scripts/w8/robocasa/content_prefix_audit_v1.py`](../scripts/w8/robocasa/content_prefix_audit_v1.py) | Audit-only recorded-state forcing, independent of older frozen v24 helpers. |
| [`scripts/w8/w8_text_audit.py`](../scripts/w8/w8_text_audit.py) | Online-vs-offline audit of the RoboMME texts (Context-for-VLA), CPU rendering. |

## How the text enters each model family: data adapters, models, policies

| File | What it does |
|---|---|
| [`scripts/groot/groot_policy.py`](../scripts/groot/groot_policy.py) | GR00T N1.6 behind the existing Context-for-VLA evaluation protocols. |
| [`scripts/groot/robomme_context_config.py`](../scripts/groot/robomme_context_config.py) | GR00T N1.6 modality config for the GR00T RoboMME dataset (Context-for-VLA). |
| [`scripts/hyvla/cvla_hyvla_data.py`](../scripts/hyvla/cvla_hyvla_data.py) | Context-for-VLA training data for Hy-Embodied-0.5-VLA. |
| [`scripts/hyvla/hyvla_model.py`](../scripts/hyvla/hyvla_model.py) | Hy-Embodied-0.5-VLA construction for Context-for-VLA: pinned upstream code (Tencent-Hunyuan/Hy-Embodied-0.5-VLA af57e750, unmodified) plus these runtime patches, all recorded in the checkpoint sidecar cvla_hyvla.json: * text verbatim: upstream prepare_language strips the prompt, maps '_' and ... |
| [`scripts/hyvla/hyvla_policy.py`](../scripts/hyvla/hyvla_policy.py) | Hy-Embodied-0.5-VLA behind the existing Context-for-VLA evaluation protocols. |
| [`scripts/ladder_dataset.py`](../scripts/ladder_dataset.py) | Staged text-ladder release: HDF5 images plus packed state/actions/prompts. |
| [`scripts/neo/cvla_neo_data.py`](../scripts/neo/cvla_neo_data.py) | NEO-VLA data side, part 2: one run's data as a VLAKit RobotDataset. |
| [`scripts/neo/cvla_neo_reader.py`](../scripts/neo/cvla_neo_reader.py) | NEO-VLA data side, part 1: our releases as VLAKit episode readers. |
| [`scripts/neo/neo_policy.py`](../scripts/neo/neo_policy.py) | NEO-VLA policy adapter for the Context-for-VLA evaluation protocol. |
| [`scripts/neo/neo_w1_policy.py`](../scripts/neo/neo_w1_policy.py) | NEO-VLA behind the W1 evaluation protocols: RoboMME (robomme-eval-v1) and RoboCasa365 (robocasa-eval-v1). |
| [`scripts/oft/cvla_oft_data.py`](../scripts/oft/cvla_oft_data.py) | Context-for-VLA training data for OpenVLA-OFT. |
| [`scripts/oft/oft_model.py`](../scripts/oft/oft_model.py) | OpenVLA-OFT for Context-for-VLA. |
| [`scripts/oft/oft_policy.py`](../scripts/oft/oft_policy.py) | OpenVLA-OFT behind the existing Context-for-VLA evaluation protocols. |
| [`scripts/w1/w1_data.py`](../scripts/w1/w1_data.py) | Training data for pi0.5 (Context-for-VLA): RoboMME and RoboCasa365 releases. |
| [`scripts/w1/w1_policy.py`](../scripts/w1/w1_policy.py) | Policy serving (Context-for-VLA): one published checkpoint, one environment per server. |
| [`scripts/xvla/cvla_xvla_data.py`](../scripts/xvla/cvla_xvla_data.py) | Context-for-VLA training data for X-VLA. |
| [`scripts/xvla/xvla_model.py`](../scripts/xvla/xvla_model.py) | X-VLA construction for Context-for-VLA: the pinned upstream code (2toINF/X-VLA 6bc2513f, models/: XVLA = Florence-2-large encoder + SoftPromptedTransformer, unmodified) and the X-VLA-Pt weights (2toINF/X-VLA-Pt c1c4a64a, fp32; tensor-identical to lerobot/xvla-base cdb7964e), driven by a thin ... |
| [`scripts/xvla/xvla_policy.py`](../scripts/xvla/xvla_policy.py) | X-VLA behind the existing Context-for-VLA evaluation protocols. |

## Closed-loop evaluation runners

| File | What it does |
|---|---|
| [`scripts/groot/h16/robocasa_eval.py`](../scripts/groot/h16/robocasa_eval.py) | RoboCasa365 closed-loop evaluation runner (Context-for-VLA). |
| [`scripts/liberomem/lmem_eval_runner.py`](../scripts/liberomem/lmem_eval_runner.py) | Closed-loop LIBERO-Mem evaluation of text conditions (Context-for-VLA). |
| [`scripts/phase0/robocasa_obs.py`](../scripts/phase0/robocasa_obs.py) | RoboCasa365 <-> pi05 observation/action conventions shared by runner, servers and checks. |
| [`scripts/renderer_identity.py`](../scripts/renderer_identity.py) | Read an existing renderer context on its main thread; never create one. |
| [`scripts/run_ladder_eval.py`](../scripts/run_ladder_eval.py) | Closed-loop LIBERO evaluation of text conditions; run in the Python 3.8 sim env. |
| [`scripts/run_libero_condition_pilot.py`](../scripts/run_libero_condition_pilot.py) | Frozen pi05_libero condition pilot; run in the official Python 3.8 client env. |
| [`scripts/w1/robomme_eval_w1.py`](../scripts/w1/robomme_eval_w1.py) | RoboMME closed-loop evaluation runner (Context-for-VLA). |

## Information read-outs: input side, feature side, layer-wise

| File | What it does |
|---|---|
| [`scripts/info_probe/build_contents.py`](../scripts/info_probe/build_contents.py) | Per-content context texts on the frame bundles (information probes, per-content table). |
| [`scripts/info_probe/build_frames.py`](../scripts/info_probe/build_frames.py) | Frames for the information probes (CPU only, no model). |
| [`scripts/info_probe/build_kin_labels.py`](../scripts/info_probe/build_kin_labels.py) | Instruction-independent decision labels from the demo kinematics (information probes, per-content table; CPU only, no model). |
| [`scripts/info_probe/build_labels.py`](../scripts/info_probe/build_labels.py) | Decision labels and action-token targets for the information probes (CPU only, no model). |
| [`scripts/info_probe/extract_groot.py`](../scripts/info_probe/extract_groot.py) | GR00T N1.6 features for the information probes. |
| [`scripts/info_probe/extract_hy.py`](../scripts/info_probe/extract_hy.py) | Hy-Embodied-0.5-VLA features for the information probes. |
| [`scripts/info_probe/extract_neo.py`](../scripts/info_probe/extract_neo.py) | NEO-VLA (VLAKit, torch) features for the information probes. |
| [`scripts/info_probe/extract_oft.py`](../scripts/info_probe/extract_oft.py) | OpenVLA-OFT features for the information probes. |
| [`scripts/info_probe/extract_pi05.py`](../scripts/info_probe/extract_pi05.py) | pi0.5 (openpi, JAX) features for the information probes. |
| [`scripts/info_probe/extract_xvla.py`](../scripts/info_probe/extract_xvla.py) | X-VLA features for the information probes. |
| [`scripts/info_probe/ip_common.py`](../scripts/info_probe/ip_common.py) | Shared helpers of the extract_<family>.py scripts (information probes). |
| [`scripts/info_probe/layer_table.py`](../scripts/info_probe/layer_table.py) | Every depth on its own (CPU only; no model). |
| [`scripts/info_probe/probe.py`](../scripts/info_probe/probe.py) | Probes for the information measures. |
| [`scripts/info_probe/probe_content.py`](../scripts/info_probe/probe_content.py) | Per-content information (information probes, per-content table). |
| [`scripts/info_probe/summarize_content.py`](../scripts/info_probe/summarize_content.py) | Tables of the per-content information probes: reads runs/info-probe/content/<env>-all.{json,npz} and <env>-<family>.{json,npz} (probe_content.py), writes markdown. python3 scripts/info_probe/summarize_content.py [--out runs/info-probe/content/summary.md] Per environment: (1) V_text (= I(C), the ... |

## Planner: the VLM that writes the context, and the closed loop around it

| File | What it does |
|---|---|
| [`scripts/part2/harness_client.py`](../scripts/part2/harness_client.py) | Runner side of the Part 2 harness (messages in obs_protocol.py). from harness_client import spawn_harness, HarnessError harness = spawn_harness(out_dir / 'harness', tables=[T], vlms=['zs9b=discovery:/path/server.json'], tokenizer=PALIGEMMA_MODEL) # only for a max_tokens budget ... |
| [`scripts/part2/harness_libero.py`](../scripts/part2/harness_libero.py) | Part 2 harness rules for LIBERO: the perception of each chunk start -> the C[0,2,5,10,11,12] text (ladder_text level L5) the LIBERO policies trained with ground-truth text read. ladder_text renders L5 from a current-oracle-v1 annotation of the simulator state. |
| [`scripts/part2/harness_lmem.py`](../scripts/part2/harness_lmem.py) | Part 2 harness rules for LIBERO-Mem: the perception of each chunk start -> the C[0,5,6]_F[P2] text (lmem_text level I+PM) the LIBERO-Mem policies trained with ground-truth text read. lmem_text renders progress and memory from the frame record of every step: 3-D positions, the gripper, the segmentation of both cameras and the benchmark's subgoal tracker. |
| [`scripts/part2/harness_robomme.py`](../scripts/part2/harness_robomme.py) | Part 2 harness rules for RoboMME, the 7 tasks without a demonstration video: the perception of each chunk start -> the progress and memory lines of C[0,5,6,7]_F[P2] (robomme_context.py, the W1 generator: "<instruction>\nprogress: ...\nmemory: ..."). |
| [`scripts/part2/harness_server.py`](../scripts/part2/harness_server.py) | Part 2 harness: its own process, reads only observation messages (obs_protocol.py) and answers each chunk start with the policy prompt. |
| [`scripts/part2/obs_protocol.py`](../scripts/part2/obs_protocol.py) | Part 2 observation messages between an environment runner and the harness. |
| [`scripts/part2/run_p2_robomme.py`](../scripts/part2/run_p2_robomme.py) | Part 2 closed-loop RoboMME evaluation: the W1 runner with the prompt written by the harness. |
| [`scripts/part2/vlm_frames.py`](../scripts/part2/vlm_frames.py) | Part 2 VLM frames: camera mosaics and per-frame perception labels computed from the simulator. |
| [`scripts/part2/vlm_generate.py`](../scripts/part2/vlm_generate.py) | Part 2 VLM perception requests against one vLLM server. |
| [`scripts/part2/vlm_schema.py`](../scripts/part2/vlm_schema.py) | Part 2 VLM perception schema. |
| [`scripts/part2/vlm_sft_data.py`](../scripts/part2/vlm_sft_data.py) | Part 2 VLM fine-tuning sets in the ms-swift format. |

## Further method files: test-time texts on LIBERO, frozen backbone, lengthened and padded text

| File | What it does |
|---|---|
| [`scripts/dyn_eval/ladder_text_dyn1.py`](../scripts/dyn_eval/ladder_text_dyn1.py) | Nested text-condition ladder shared by corpus packing and rollout evaluation. |
| [`scripts/dyn_eval/libero_dyn_probes.py`](../scripts/dyn_eval/libero_dyn_probes.py) | Test-time state-text probes of the +dyn LIBERO evaluation. |
| [`scripts/dyn_eval/libero_sim_annotations.py`](../scripts/dyn_eval/libero_sim_annotations.py) | Simulator annotations of every LIBERO closed-loop frame (+dyn LIBERO evaluation), used next to the runner. |
| [`scripts/w1frz/w1frz_freeze.py`](../scripts/w1frz/w1frz_freeze.py) | Freeze switch of the frozen-backbone pi0.5 runs (Context-for-VLA; training factor +frozen): the pi0.5 RoboMME W1 recipe with the PaliGemma backbone frozen and only the action expert trained. run.json 'freeze' = {'spec': 'paligemma', 'version': VERSION, 'expected_split': param_split() summary, 'reference': fingerprint of the frozen leaves of bfloat16(pi05_base)}. |
| [`scripts/w1frz/train_w1frz.py`](../scripts/w1frz/train_w1frz.py) | Training entry for the frozen-backbone pi0.5 runs (Context-for-VLA; training factor +frozen): train_w1.py's main() (the shared W1 training code) with the PaliGemma backbone frozen. train_w1.py is not edited; this entry imports it, replaces one of its module functions and ... |
| [`scripts/liberomem/lmem-l4-table-20261111b.json`](../scripts/liberomem/lmem-l4-table-20261111b.json) | Lookup table of the lengthened LIBERO-Mem text (rewritten templates; values are filled back by code). |
| [`scripts/w7l/w7l_text.py`](../scripts/w7l/w7l_text.py) | RoboMME lengthened text (training and evaluation): the same facts written longer, and padding without information. |
| [`scripts/w7l/pad-1k.json`](../scripts/w7l/pad-1k.json) | Padding blocks of the padded RoboMME text: unrelated true facts chosen by rule. |

## Training entries

| File | What it does |
|---|---|
| [`scripts/train_ladder.py`](../scripts/train_ladder.py) | Text-ladder post-training: project data adapter into unmodified OpenPI train.main. |
| [`scripts/w1/train_w1.py`](../scripts/w1/train_w1.py) | Wave-1 training entry: pi0.5 on RoboMME, RoboCasa365 or both, under one text condition; resumable. |
| [`scripts/groot/launch_finetune_ctx.py`](../scripts/groot/launch_finetune_ctx.py) | GR00T N1.6 fine-tuning launcher for Context-for-VLA. |
| [`scripts/hyvla/train_hyvla_ctx.py`](../scripts/hyvla/train_hyvla_ctx.py) | Context-for-VLA training entry for Hy-Embodied-0.5-VLA (2026-10-04), launched by `accelerate launch` (one process per GPU; DeepSpeed ZeRO-2, bf16). |
| [`scripts/xvla/train_xvla_ctx.py`](../scripts/xvla/train_xvla_ctx.py) | Context-for-VLA training entry for X-VLA (2026-10-06), launched by `accelerate launch --mixed_precision bf16` (one process per GPU, DDP), as upstream train.py (2toINF/X-VLA 6bc2513f): fp32 weights under bf16 autocast, AdamW over the upstream parameter groups (vlm / transformer_core / soft_prompts / ... |
| [`scripts/oft/train_oft_ctx.py`](../scripts/oft/train_oft_ctx.py) | Context-for-VLA training entry for OpenVLA-OFT (2026-10-06), one process per GPU under torchrun (DDP, as upstream vla-scripts/finetune.py). |

## More closed-loop runners

| File | What it does |
|---|---|
| [`scripts/libero_plus/run_perturbation_eval.py`](../scripts/libero_plus/run_perturbation_eval.py) | Closed-loop LIBERO-Plus / LIBERO-PRO perturbation evaluation of one policy server; run in the fork's own isolated sim venv (prepare_libero_plus_envs.sh), Python 3.8. Deliverable (b) of the evaluation-only integration (the project notes). |
| [`scripts/part2/run_p2_lmem.py`](../scripts/part2/run_p2_lmem.py) | Part 2 closed-loop LIBERO-Mem evaluation: the bundle's LIBERO-Mem runner with the prompt written by the harness (Context-for-VLA, 2026-11-04; a project note sections 4-5, a project note- 20261101.md section 6). |
| [`scripts/part2/run_p2_robocasa.py`](../scripts/part2/run_p2_robocasa.py) | Part 2 closed-loop RoboCasa365 evaluation: the bundle's RoboCasa runner with the prompt written by the harness (Context-for-VLA, 2026-11-03; a project note 2.1 and 5, a project note- 20261103.md). |
