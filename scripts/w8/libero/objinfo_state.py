"""Simulator side of the LIBERO object-information texts (Context-for-VLA, 2026-10-27; the experiment record, the experiment record;
objinfo_tasks.py says which objects are read). Python 3.8, the LIBERO sim runtime; numpy only through the simulator.

object_record(env, omap) -> {ref: value} of the task's refs at the current simulator state:
  object   the 3 x 3 rotation matrix of the object's root body in the world frame, row-major, 9 floats rounded to 6
           decimals (data.body_xmat of the root body: what the object looks like in the world, never where it is)
  state    'open' | 'closed' | 'partly open' (drawers, the microwave: is_open() / is_close() as posttrain_context.produce
           reads them for the unary goals) or 'on' | 'off' (the stove: turn_on())
  fixture  None (a fixed object; nothing is read)
The orientation label is NOT decided here: it is the text module's rule over the stored rotation (ladder_text_objinfo.
orientation), so one record serves every rule and the replay is not repeated when a threshold is argued about.

frame_record_obj(env, obs, emap, omap) -> w8_libero_state.frame_record(env, obs, emap) plus 'obj' = object_record. The
object record is read FIRST, before the segmentation renders of frame_record: the offline replay (objinfo_replay.py, no
renders) and the online runner (renders every frame) then read the same simulator arrays at the same point. One code path
for both: the release builder reads 'obj' from the replay record, the evaluation overlay calls frame_record_obj at every
env step.
"""
import hashlib

import objinfo_tasks as OT

VERSION = 'objinfo-state-v1'
ROUND = 6


def _objects(domain):
    out = {}
    for attr in ('objects_dict', 'fixtures_dict'):
        out.update(getattr(domain, attr, None) or {})
    return out


class ObjectMap:
    """The task's refs -> what to read from the simulator (built once per episode, after env.reset)."""

    def __init__(self, env, instruction):
        domain = env.env
        model = env.sim.model
        objects = _objects(domain)
        self.instruction = instruction
        self.items = []
        for ref in OT.TASK_REFS[instruction]:
            asset, kind, src = OT.REFS[ref]
            if kind == 'object':
                self.items.append((ref, 'object', model.body_name2id(objects[ref].root_body)))
            elif kind == 'state':
                entity, what = src
                if entity not in domain.object_states_dict:
                    raise KeyError('no object state for %s' % entity)
                self.items.append((ref, what, entity))
            else:
                self.items.append((ref, 'fixture', None))

    def record(self, env):
        import numpy as np
        domain = env.env
        out = {}
        for ref, kind, x in self.items:
            if kind == 'object':
                rot = np.asarray(env.sim.data.body_xmat[x], dtype='float64').reshape(-1)
                out[ref] = [round(float(v), ROUND) for v in rot]
            elif kind == 'open':
                st = domain.object_states_dict[x]
                out[ref] = 'open' if st.is_open() else ('closed' if st.is_close() else 'partly open')
            elif kind == 'turn':
                out[ref] = 'on' if domain.object_states_dict[x].turn_on() else 'off'
            else:
                out[ref] = None
        return out


def object_record(env, omap):
    return omap.record(env)


def frame_record_obj(env, obs, emap, omap):
    import w8_libero_state as st
    obj = omap.record(env)                       # before any render of frame_record
    rec = st.frame_record(env, obs, emap)
    rec['obj'] = obj
    return rec


def module_sha256() -> str:
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
