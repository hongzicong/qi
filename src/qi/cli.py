"""Qi v2 configuration inspection and explicit offline inference entry point."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from qi.configuration import EngineConfig
from qi.specs import InferenceRequest, Observation


def read_observation(path, *, prompt, sample_format):
    with np.load(path,allow_pickle=False) as data:
        if sample_format=='droid':
            cameras={name:data[f'observation.image.{name}'].copy() for name in (
                'wrist_image_left','exterior_image_1_left','exterior_image_2_left')}
            state={name:data[name].copy() for name in ('joint_position','gripper_position')}
        else:
            cameras={key.removeprefix('camera/'):data[key].copy() for key in data.files if key.startswith('camera/')}
            state=({key.removeprefix('state/'):data[key].copy() for key in data.files if key.startswith('state/')}
                   if 'state' not in data else data['state'].copy())
        kwargs={key:data[key].copy() for key in ('context','context_mask') if key in data}
    return Observation(cameras,state,prompt=prompt,schema=sample_format,**kwargs)


def main():
    parser=argparse.ArgumentParser(description='Qi WAM inference engine')
    parser.add_argument('command',choices=['describe','infer'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--observation')
    parser.add_argument('--sample-format',choices=['named','droid'],default='named')
    parser.add_argument('--prompt',default='')
    parser.add_argument('--mode',choices=['action','video','joint'],default='action')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--sampler',default='{}',help='JSON object of native sampler options')
    parser.add_argument('--output',default='qi-result.npz')
    args=parser.parse_args()
    config=EngineConfig.read(args.config)
    if args.command=='describe':
        from qi.pipelines import register_builtins
        from qi.registry import models
        register_builtins()
        report=models.get(config.model.family).describe(config.model,config.device)
        print(json.dumps(asdict(report),indent=2))
        return
    if not args.observation: parser.error('infer requires --observation')
    obs=read_observation(args.observation,prompt=args.prompt,sample_format=args.sample_format)
    request=InferenceRequest(obs,mode=args.mode,seed=args.seed,sampler=json.loads(args.sampler))
    with config.load() as engine:
        engine.prepare([request])
        with engine.open_session() as session:
            result=session.infer(request)
    payload={}
    if result.actions is not None: payload['actions']=result.actions.values
    if result.video is not None: payload['video']=np.asarray(result.video)
    np.savez_compressed(args.output,**payload)
    metadata=asdict(result)
    metadata.pop('video');metadata.pop('actions')
    metadata['action_schema']=asdict(config.model.action_schema)
    Path(str(args.output)+'.json').write_text(json.dumps(metadata,indent=2,default=str)+'\n')


if __name__=='__main__':
    main()
