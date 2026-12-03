"""Deterministic RoboCasa365 reset scenes (2026-11-03, Context-for-VLA Context-for-VLA).

robocasa Counter.get_reset_regions (models/fixtures/counter.py) de-duplicates the candidate counter-top geoms with
`list(set(valid_geoms))`. The geoms are XML elements hashed by memory address, so their order, and with it which
region the seeded env.rng.choice picks (and, when an object then does not fit, the layout drawn on the retry),
changes from one reset to the next even with the same seed: in the registered RoboCasa evaluations about 1 cell in
6 has arms that started from different scenes. apply() makes that line keep first-seen order (dict.fromkeys); it is
the only set() call in that module, and the region is still drawn from the same seeded env.rng, so a scene becomes
a function of the episode seed alone. Apply it before the first gym.make; every arm of a comparison must run with
the same setting.
"""
import inspect
import re

VERSION = 'robocasa-region-order-v1'


def _first_seen(items=()):
    return dict.fromkeys(items)


def apply():
    import robocasa.models.fixtures.counter as counter
    if getattr(counter, '_cvla_region_order', None) == VERSION:
        return VERSION
    source = inspect.getsource(counter)
    calls = re.findall(r'(?<![\w.])set\(', source)
    if len(calls) != 1 or 'valid_geoms = list(set(valid_geoms))' not in source:
        raise RuntimeError('robocasa counter.py changed (%d set() calls); %s does not apply' % (len(calls), VERSION))
    counter.set = _first_seen
    counter._cvla_region_order = VERSION
    return VERSION
