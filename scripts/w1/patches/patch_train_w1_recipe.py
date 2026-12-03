"""Patch the code-2c train_w1.py (cooldown patch applied) for the 2026-10-02 RoboCasa official-recipe anchor.

Adds run.json fields (absent/None: unchanged behaviour, so every earlier run.json trains exactly as before):
  lr_schedule_override  {"warmup_steps", "peak_lr", "decay_steps", "decay_lr"}: openpi CosineDecaySchedule with these
                        values instead of the pi05_libero one (RoboCasa365 pi05_pretrain_human300: 1000, 2.5e-5,
                        100000, 2.5e-6). Exclusive with lr_cooldown.
  ema_decay             float: TrainConfig.ema_decay instead of pi05_libero's 0.999 (openpi default and RoboCasa365: 0.99).
batch_size and steps already come from run.json.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
t = open(src).read()


def sub(old, new):
    global t
    assert t.count(old) == 1, ('patch anchor not unique/missing', old[:80])
    t = t.replace(old, new)


sub('''def lr_schedule_for(a, base_schedule):
    """The run's schedule: base pi05_libero one, or CooldownSchedule when run.json carries lr_cooldown."""
    c = getattr(a, 'lr_cooldown', None)
''', '''def lr_schedule_for(a, base_schedule):
    """The run's schedule: base pi05_libero one, CooldownSchedule when run.json carries lr_cooldown, or an openpi
    CosineDecaySchedule when it carries lr_schedule_override (2026-10-02 official-recipe anchor)."""
    c = getattr(a, 'lr_cooldown', None)
    o = getattr(a, 'lr_schedule_override', None)
    if o:
        if c:
            raise RuntimeError('lr_cooldown and lr_schedule_override are exclusive')
        keys = {'warmup_steps', 'peak_lr', 'decay_steps', 'decay_lr'}
        if set(o) != keys:
            raise RuntimeError('lr_schedule_override needs exactly %s: %s' % (sorted(keys), o))
        import openpi.training.optimizer as optimizer
        return optimizer.CosineDecaySchedule(warmup_steps=int(o['warmup_steps']), peak_lr=float(o['peak_lr']),
                                             decay_steps=int(o['decay_steps']), decay_lr=float(o['decay_lr']))
''')

sub("""        lr_schedule=lr_schedule_for(a, base.lr_schedule))""",
    """        lr_schedule=lr_schedule_for(a, base.lr_schedule),
        ema_decay=base.ema_decay if getattr(a, 'ema_decay', None) is None else float(a.ema_decay))""")

sub("""    a.lr_cooldown, a.wandb_enabled = None, True
""", """    a.lr_cooldown, a.wandb_enabled = None, True
    a.lr_schedule_override, a.ema_decay = None, None
""")

sub("""        a.wandb_enabled = bool(run.get('wandb_enabled', True))
""", """        a.wandb_enabled = bool(run.get('wandb_enabled', True))
        a.lr_schedule_override = run.get('lr_schedule_override')
        a.ema_decay = run.get('ema_decay')
""")

open(dst, 'w').write(t)
print('patched', dst)
