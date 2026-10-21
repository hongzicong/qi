import sys,json,time
from pathlib import Path
from dataclasses import replace
import numpy as np
from qi import ReuseSpec
from qi.cli import read_observation
from qi import InferenceRequest
from qi.configuration import EngineConfig

variant=sys.argv[1]
reuse=sys.argv[2] if len(sys.argv)>2 else 'none'
config=EngineConfig.read(f'/mnt/others/qi/configs/engine/cosmos3_{variant}_droid_h200.json')
config=replace(config,reuse=ReuseSpec(reuse))
obs=read_observation('/mnt/others/datasets/Cosmos3-DROID-offline-500/cache/episode_055464.npz',prompt='pick up the cup',sample_format='droid')
request=InferenceRequest(obs,seed=42)
start=time.perf_counter()
with config.load() as engine:
    load_s=time.perf_counter()-start
    engine.prepare([request])
    with engine.open_session() as session:
        first=session.infer(request)
        session.reset()
        second=session.infer(request)
        actions=first.actions.values
        assert actions.shape==(32,8) and np.isfinite(actions).all()
        difference=float(np.max(np.abs(actions-second.actions.values)))
        np.testing.assert_allclose(actions,second.actions.values,rtol=0,atol=1e-5)
        prefix=f'/tmp/qi-validation-20261021/{variant}-{reuse}'
        np.save(prefix+'-actions.npy',actions)
        report={'variant':variant,'reuse':reuse,'load_seconds':load_s,'shape':list(actions.shape),
                'finite':True,'reset_repeat_max_abs':difference,'timings':dict(first.timings),
                'cache_stats':dict(first.cache_stats),'sample':'episode_055464.npz',
                'prompt':'pick up the cup','seed':42,'quality_evaluation':False}
        Path(prefix+'.json').write_text(json.dumps(report,indent=2,default=str))
        print(json.dumps(report,default=str),flush=True)
