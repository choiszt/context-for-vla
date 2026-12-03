#!/usr/bin/env python3
"""Fresh-environment, common-corpus regeneration on CPU; finite and resumable.

Every frame's images, proprioception and context come from the same observation,
before the current expert action. Failures are retained and explicitly counted;
publication of an eligible split is a separate step. No training is launched.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time
import h5py
import numpy as np


def atomic(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data)+'\n')
    tmp.replace(path)


def run_episode(job):
    root, output, row=job
    root,output=Path(root),Path(output)
    eid=row['episode_index']
    dest=output/'episodes'/('episode_%06d.h5'%eid)
    receipt=dest.with_suffix('.json')
    if receipt.exists() and dest.exists():
        return json.loads(receipt.read_text())
    os.environ.update(MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LP_NUM_THREADS='1',
                      LIBERO_CONFIG_PATH=str(output/'libero-config'))
    libero=root/'third_party/openpi/third_party/libero/libero/libero'
    sys.path.insert(0,str(libero.parent.parent))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    from posttrain_context import produce
    with h5py.File(row['raw_file'],'r') as f:
        initial=f['data'][row['raw_demo']]['states'][0]
        raw=f['data'][row['raw_demo']]['actions'][()]
    actions=[]
    for act in raw:
        previous=actions[-1] if actions else None
        if np.linalg.norm(act[:-1])<1e-4 and (previous is None or act[-1]==previous[-1]):continue
        actions.append(act)
    actions=np.asarray(actions)
    if hashlib.sha256(actions.astype('<f4').tobytes()).hexdigest()!=row['action_sha256']:
        raise ValueError('Action identity mismatch')
    random.seed(0);np.random.seed(0)
    started=time.monotonic()
    env=ControlEnv(bddl_file_name=str(libero/'bddl_files'/row['suite']/row['bddl']),
        has_renderer=False,has_offscreen_renderer=True,use_camera_obs=True,camera_heights=256,camera_widths=256)
    try:
        env.seed(0);env.reset();obs=env.set_init_state(initial)
        for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        body_pos=env.sim.model.body_pos.copy();body_quat=env.sim.model.body_quat.copy()
        images=np.empty((len(actions),2,256,256,3),dtype=np.uint8)
        states=[];annotations=[]
        for i,act in enumerate(actions):
            states.append(np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']])
            images[i,0]=obs['agentview_image'][::-1,::-1]
            images[i,1]=obs['robot0_eye_in_hand_image'][::-1,::-1]
            annotations.append(produce(env,obs))
            obs,_,_,_=env.step(act.tolist())
        success=bool(env.check_success())
        temp=dest.with_suffix('.partial')
        with h5py.File(temp,'w') as f:
            f.create_dataset('image',data=images,compression='gzip',compression_opts=1,chunks=(1,1,256,256,3))
            f.create_dataset('state',data=np.asarray(states,dtype=np.float32))
            f.create_dataset('actions',data=actions.astype(np.float32))
            f.create_dataset('initial_sim_state',data=initial)
            f.create_dataset('initial_model_body_pos',data=body_pos)
            f.create_dataset('initial_model_body_quat',data=body_quat)
            f.create_dataset('context_json',data=np.asarray([json.dumps(x) for x in annotations],dtype=object),dtype=h5py.string_dtype())
            f.attrs['instruction']=row['instruction'];f.attrs['source_episode']=eid
            f.attrs['success_diagnostic_only']=success
            f.attrs['initialization']='fresh domain; seed 0 before constructor; one reset; raw initial qpos/qvel; 10 settle steps'
        temp.replace(dest)
        result={'episode_index':eid,'frames':len(actions),'instruction':row['instruction'],'success':success,
                'elapsed_s':time.monotonic()-started,'bytes':dest.stat().st_size,'status':'generated_requires_review'}
        atomic(receipt,result)
        return result
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,required=True)
    p.add_argument('--index',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=16)
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',LP_NUM_THREADS='1')
    for part in ('episodes','libero-config'):(a.output/part).mkdir(parents=True,exist_ok=True)
    lib=a.project_root/'third_party/openpi/third_party/libero/libero/libero'
    (a.output/'libero-config/config.yaml').write_text(json.dumps({'benchmark_root':str(lib),'bddl_files':str(lib/'bddl_files'),
        'init_states':str(lib/'init_files'),'assets':str(lib/'assets'),'datasets':str(a.output)}))
    identity={'code':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),Path(__file__).with_name('posttrain_context.py')]},
        'index_sha256':hashlib.sha256(a.index.read_bytes()).hexdigest(),'renderer':'OSMesa CPU',
        'source':'fresh shared replay; not appended to converted OpenPI images'}
    file=a.output/'identity.json'
    if file.exists() and json.loads(file.read_text())!=identity:raise ValueError('Immutable corpus identity changed')
    atomic(file,identity)
    rows=json.loads(a.index.read_text())['episodes']
    if a.limit:rows=rows[:a.limit]
    done=[];failed=[]
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs={pool.submit(run_episode,(str(a.project_root),str(a.output),r)):r for r in rows}
        for future in as_completed(jobs):
            try:done.append(future.result())
            except Exception as exc:failed.append({'episode_index':jobs[future]['episode_index'],'error':repr(exc)})
            summary={'status':'running','completed':len(done),'successful':sum(r['success'] for r in done),'errors':failed,
                'total':len(rows),'frames':sum(r['frames'] for r in done),'elapsed_s':time.monotonic()-started,'gpu_count':0}
            atomic(a.output/'status.json',summary)
            print(json.dumps(summary),flush=True)
    summary['status']='complete_requires_dataset_review'
    atomic(a.output/'status.json',summary)
    if failed:raise SystemExit(1)


if __name__=='__main__':main()
