"""Versioned current-state oracle, shared by annotation and rollout evaluation.

Only the task goal specification and current simulation observation are read.
No demonstration actions, future states, final outcome, or episode index enter
this producer. Subtask is a nearest-unfinished-goal heuristic, not human truth.
"""
import re
import numpy as np

VERSION = 'current-oracle-v1'


def label(name):
    return re.sub(r'_+', ' ', name).strip()


def produce(env, obs):
    from libero_conditions import opencv_to_policy_uv, projected_relation
    from robosuite import macros
    from robosuite.utils.camera_utils import get_camera_transform_matrix
    domain = env.env
    goals = domain.parsed_problem['goal_state']
    if any(len(g) not in (2, 3) or g[0].lower() not in ('on', 'in', 'open', 'close', 'turnon', 'turnoff') for g in goals):
        raise ValueError('Unimplemented goal semantics: ' + repr(goals))
    xyz = {}
    for name in sorted({x for goal in goals for x in goal[1:]}):
        state = domain.object_states_dict[name]
        if state.object_state_type == 'site':
            # Identical to SiteObjectState.get_geom_state()['pos'], without its unused quaternion:
            # numba eigh in mat2quat fails to converge for some drawer-region orientations
            # (libero_10 task 3, evaluation init 0 at step 0), which aborted L4/L5 episodes.
            pos = domain.sim.data.get_site_xpos(state.object_name)
        else:
            pos = state.get_geom_state()['pos']
        xyz[name] = np.asarray(pos).copy()
    camera = get_camera_transform_matrix(env.sim, 'agentview', 256, 256)
    uv = {}
    for name, pos in xyz.items():
        p = camera @ np.r_[pos, 1.0]
        if not np.isfinite(p).all() or p[2] <= 0:
            raise ValueError('Invalid projected goal entity: ' + name)
        uv[name] = opencv_to_policy_uv(*(p[:2] / p[2]), 256, 256, macros.IMAGE_CONVENTION)
    facts = []
    satisfied = [bool(domain._eval_predicate(g)) for g in goals]
    for goal in goals:
        if len(goal) == 3:
            a, b = goal[1:]
            if all(0 <= v <= 1 for v in uv[a] + uv[b]):
                relation, _ = projected_relation(uv[a], uv[b])
                facts.append('%s is %s %s in the front image' % (label(a), relation, label(b)))
            else:
                facts.append('%s or %s projects outside the front image' % (label(a), label(b)))
        else:
            obj = domain.object_states_dict[goal[1]]
            if goal[0].lower() in ('open', 'close'):
                value = 'open' if obj.is_open() else ('closed' if obj.is_close() else 'partly open')
            else:
                value = 'on' if obj.turn_on() else 'off'
            facts.append('%s is %s' % (label(goal[1]), value))
    held = []
    for name in {g[1] for g in goals}:
        state = domain.object_states_dict[name]
        if state.object_state_type == 'object' and not state.is_fixture:
            obj = domain.get_object(name)
            if domain._check_grasp(domain.robots[0].gripper, obj.contact_geoms):
                held.append(name)
    candidates = [i for i, g in enumerate(goals) if not satisfied[i] or g[1] in held]
    eef = np.asarray(obs['robot0_eef_pos'])
    if candidates:
        chosen = min(candidates, key=lambda i: (goals[i][1] not in held, float(np.linalg.norm(xyz[goals[i][1]] - eef)), i))
        goal = goals[chosen]
        pred, subject = goal[:2]
        if len(goal) == 3:
            if subject in held:
                subtask = 'place %s %s %s' % (label(subject), 'inside' if pred.lower() == 'in' else 'on', label(goal[2]))
            else:
                distance = float(np.linalg.norm(xyz[subject] - eef))
                subtask = ('grasp ' if distance < 0.06 else 'approach ') + label(subject)
        else:
            verbs = {'open': 'open', 'close': 'close', 'turnon': 'turn on', 'turnoff': 'turn off'}
            subtask = verbs[pred.lower()] + ' ' + label(subject)
    else:
        chosen = None
        subtask = 'release the gripper and let the objects settle'
    return {'scene': '; '.join(dict.fromkeys(facts)) + '.', 'subtask': subtask + '.',
            'selected_goal': chosen, 'current_predicates': satisfied, 'held': sorted(held),
            'world_xyz': {k: v.tolist() for k, v in xyz.items()}, 'policy_uv': uv,
            'producer': VERSION, 'privileged': True, 'subtask_method': 'nearest unfinished goal or grasped goal object'}


def prompt(instruction, annotation, condition):
    if condition == 'S0':
        return instruction
    fields = [instruction]
    if condition in ('S1', 'S3'):
        fields.append('Scene: ' + annotation['scene'])
    if condition in ('S2', 'S3'):
        fields.append('Current subtask: ' + annotation['subtask'])
    if condition not in ('S1', 'S2', 'S3'):
        raise ValueError('Unknown condition: ' + condition)
    return '\n'.join(fields)
