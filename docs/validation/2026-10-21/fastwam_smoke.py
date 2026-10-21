import json,time,sys
from dataclasses import replace
from pathlib import Path
import numpy as np
from qi import InferenceRequest, Observation, PrecisionSpec, ReuseSpec
from qi.configuration import EngineConfig

config = EngineConfig.read('/mnt/others/qi/configs/engine/fastwam_joint_libero_h200.json')
kind = sys.argv[1] if len(sys.argv)>1 else 'bf16'
reuse = sys.argv[2] if len(sys.argv)>2 else 'none'
config = replace(config, precision=PrecisionSpec(kind), reuse=ReuseSpec(reuse))
prefix=f'/tmp/qi-validation-20261021/fastwam-{kind}-{reuse}'
# Synthetic shape smoke only: this intentionally does not measure task quality.
request = InferenceRequest(Observation(
    {'condition':np.zeros((224,448,3),np.uint8)}, np.zeros(8,np.float32),
    context=np.zeros((1,128,4096),np.float32), context_mask=np.ones((1,128),bool)),
    sampler={'action_horizon':32,'num_video_frames':9,'num_inference_steps':10},seed=42)
start=time.perf_counter()
with config.load() as engine:
    loaded=time.perf_counter()
    engine.prepare([request])
    with engine.open_session() as session:
        result=session.infer(request)
        np.save(prefix+'-actions.npy',result.actions.values)
        assert result.actions.values.shape == (32,7) and np.isfinite(result.actions.values).all()
        session.reset()
        repeated=session.infer(request)
        np.testing.assert_allclose(result.actions.values,repeated.actions.values,rtol=0,atol=1e-5)
        report={'precision':kind,'reuse':reuse,'reset_repeat_max_abs':float(np.max(np.abs(result.actions.values-repeated.actions.values))), 'regions':len(result.precision_plan.regions),'cache_stats':dict(result.cache_stats),'load_seconds':loaded-start,'shape':list(result.actions.values.shape),
                'finite':bool(np.isfinite(result.actions.values).all()),'timings':dict(result.timings),
                'input':'synthetic RGB/state/text embeddings; smoke only',
                'gripper_schema':result.actions.schema.gripper}
        print(json.dumps(report),flush=True)
        Path(prefix+'.json').write_text(json.dumps(report,indent=2))
