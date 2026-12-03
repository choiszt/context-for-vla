"""Patch code-2's train_w1.py for the 2026-10-02 RoboCasa learning-rate cooldown diagnostic (minimal, additive).

Adds run.json fields:
  lr_cooldown    {"decay_start": S0, "decay_end": S1, "end_lr": x}: the pi05_libero schedule (warmup 10k to 5e-5,
                 then constant) up to S0, then linear decay to end_lr at S1. Absent/None: unchanged schedule.
  wandb_enabled  false keeps a branch run from logging into the W&B run of the train state it resumes.
Every run.json without these fields behaves exactly as before.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
t = open(src).read()


def sub(old, new):
    global t
    assert t.count(old) == 1, ('patch anchor not unique/missing', old[:80])
    t = t.replace(old, new)


sub("""          'EMA 0.999, action horizon 10, max_token_len 256, discrete_state_input False')
""", """          'EMA 0.999, action horizon 10, max_token_len 256, discrete_state_input False')


@dataclasses.dataclass(frozen=True)
class CooldownSchedule:
    \"\"\"2026-10-02 RoboCasa diagnostic: the pi05_libero schedule (openpi CosineDecaySchedule warmup 10k -> 5e-5,
    decay_steps 1M to 5e-5, i.e. constant after warmup) up to decay_start, then linear decay to end_lr at
    decay_end. Equal to the base schedule before decay_start, so a run resumed from the train state of step
    decay_start - 1 differs from the original run only in the decay.\"\"\"
    warmup_steps: int = 10_000
    peak_lr: float = 5e-5
    base_decay_steps: int = 1_000_000
    base_decay_lr: float = 5e-5
    decay_start: int = 30_000
    decay_end: int = 33_000
    end_lr: float = 0.0

    def create(self):
        import jax.numpy as jnp
        import optax
        base = optax.warmup_cosine_decay_schedule(init_value=self.peak_lr / (self.warmup_steps + 1),
                                                  peak_value=self.peak_lr, warmup_steps=self.warmup_steps,
                                                  decay_steps=self.base_decay_steps, end_value=self.base_decay_lr)
        span = float(self.decay_end - self.decay_start)
        start_lr = base(self.decay_start)

        def schedule(step):
            frac = jnp.clip((step - self.decay_start) / span, 0.0, 1.0)
            return jnp.where(step < self.decay_start, base(step), start_lr + frac * (self.end_lr - start_lr))

        return schedule


def lr_schedule_for(a, base_schedule):
    \"\"\"The run's schedule: base pi05_libero one, or CooldownSchedule when run.json carries lr_cooldown.\"\"\"
    c = getattr(a, 'lr_cooldown', None)
    if not c:
        return base_schedule
    expected = dict(warmup_steps=10_000, peak_lr=5e-5, decay_steps=1_000_000, decay_lr=5e-5)
    got = {k: getattr(base_schedule, k, None) for k in expected}
    if got != expected:
        raise RuntimeError('pi05_libero lr schedule changed in the pin: %s' % got)
    s = CooldownSchedule(decay_start=int(c['decay_start']), decay_end=int(c['decay_end']), end_lr=float(c.get('end_lr', 0.0)))
    if not 0 < s.decay_start < s.decay_end <= a.steps:
        raise RuntimeError('lr_cooldown window %s outside the run (steps %d)' % (c, a.steps))
    return s
""")

sub("""        resume=a.resume_step is not None, wandb_enabled=True)""",
    """        resume=a.resume_step is not None, wandb_enabled=bool(getattr(a, 'wandb_enabled', True)),
        lr_schedule=lr_schedule_for(a, base.lr_schedule))""")

sub("""    a = p.parse_args(argv)
    if a.run_json is not None:""", """    a = p.parse_args(argv)
    a.lr_cooldown, a.wandb_enabled = None, True
    if a.run_json is not None:""")

sub("""        a.checkpoint_root = a.checkpoint_root or a.local_root / 'checkpoints'
""", """        a.checkpoint_root = a.checkpoint_root or a.local_root / 'checkpoints'
        a.lr_cooldown = run.get('lr_cooldown')
        a.wandb_enabled = bool(run.get('wandb_enabled', True))
""")

open(dst, 'w').write(t)
print('patched', dst)
