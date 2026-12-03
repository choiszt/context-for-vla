#!/usr/bin/env python3
"""Render fixed initial states and audit current-state condition extraction."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument('--openpi-root', type=Path, required=True)
p.add_argument('--output-dir', type=Path, required=True)
a = p.parse_args()
root = a.openpi_root.resolve()
out = a.output_dir.resolve()
out.mkdir(parents=True, exist_ok=True)
libero = root / 'third_party/libero/libero/libero'
cfgdir = out / 'libero-config'
cfgdir.mkdir(exist_ok=True)
(cfgdir / 'config.yaml').write_text(json.dumps({
    'benchmark_root': str(libero), 'bddl_files': str(libero / 'bddl_files'),
    'init_states': str(libero / 'init_files'), 'datasets': str(libero.parent / 'datasets'),
    'assets': str(libero / 'assets')}))
os.environ['LIBERO_CONFIG_PATH'] = str(cfgdir)
sys.path[:0] = [str(root / 'third_party/libero'), str(root / 'packages/openpi-client/src')]
import numpy as np
from PIL import Image, ImageDraw
from libero.libero import benchmark
from libero_conditions import current_oracle_facts, make_condition, TASK_IDS

spec = importlib.util.spec_from_file_location('official_libero_main', root / 'examples/libero/main.py')
official = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = official
spec.loader.exec_module(official)
suite = benchmark.get_benchmark_dict()['libero_10']()
rows = []
for task_id in TASK_IDS:
    task = suite.get_task(task_id)
    env, instruction = official._get_libero_env(task, 256, 7)
    try:
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(task_id)[0])
        for _ in range(10):
            obs, _, _, _ = env.step(official.LIBERO_DUMMY_ACTION)
        facts = current_oracle_facts(env, task_id, obs['agentview_image'].shape)
        rgb = np.ascontiguousarray(obs['agentview_image'][::-1, ::-1])
        image = Image.fromarray(rgb)
        image.save(out / ('task%02d-policy.png' % task_id))
        draw = ImageDraw.Draw(image)
        for name, point in facts['points'].items():
            u, v = point['policy_uv']
            x, y = u * 255, v * 255
            draw.ellipse((x-4,y-4,x+4,y+4), fill='red')
            draw.text((max(0,min(150,x)),max(0,min(245,y+5))), name, fill='red')
        image.save(out / ('task%02d-projection.png' % task_id))
        row = {'task_id':task_id, 'task_name':task.name, 'instruction':instruction,
               'facts':facts, 'conditions':{c:make_condition(instruction,facts,c)
                    for c in ('baseline','correct','mismatched','redundant')},
               'backend':os.environ.get('MUJOCO_GL')}
        rows.append(row)
        (out / 'geometry.json').write_text(json.dumps(rows,indent=2))
        print(json.dumps({'task_id':task_id,'instruction':instruction,'facts':facts['facts']}),flush=True)
    finally:
        env.close()
print('SIMULATION_PREFLIGHT_PASS',flush=True)
