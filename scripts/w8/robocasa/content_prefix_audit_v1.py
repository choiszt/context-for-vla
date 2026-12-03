"""Audit-only recorded-state forcing, independent of older frozen v24 helpers.

Appliance latches are restored from the previous observed frame, not from any
offline label or future frame. Production context modules do not import this.
"""
import copy
from pathlib import Path


class ContentPrefixBase:
    def __init__(self,args,item,env):
        import robocasa.utils.lerobot_utils as LU
        self.states=LU.get_episode_states(Path(args.dataset_dir),int(item['dataset_episode']))
        self.frames={};self.forced=0;self.beyond=0
        env.sim.set_state_from_flattened(self.states[0]);env.sim.forward()
        self.fixture_latches=self._latches(env)

    @staticmethod
    def _latches(env):
        return {name:copy.deepcopy(fx._turned_on) for name,fx in env.fixtures.items()
                if hasattr(fx,'_turned_on')}

    def force(self,env,frame):
        import w8rc_state as st
        if frame>=len(self.states):self.beyond+=1;return
        for name,value in self.fixture_latches.items():
            env.fixtures[name]._turned_on=copy.deepcopy(value)
        st.set_recorded(env,self.states[frame]);self.forced+=1

    def result(self):
        return dict(version='content-full-prefix-state-forcing-v1',forced=self.forced,
                    beyond_states=self.beyond,states=len(self.states),
                    fixture_latch_restore='previous-audited-prefix-before-recorded-update-v1',
                    frames={str(k):v for k,v in sorted(self.frames.items())})
