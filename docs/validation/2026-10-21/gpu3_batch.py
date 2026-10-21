import json,os,subprocess,sys,time
from pathlib import Path
root=Path('/tmp/qi-validation-20261021')
cases=[('edge-sparse-final',['cosmos_smoke.py','edge','sparse_wam'])]
cases += [(f'fastwam-{kind}-{reuse}',['fastwam_smoke.py',kind,reuse]) for kind,reuse in [
    ('bf16','sparse_wam'),('int4','none'),('int8','none'),('fp8','none'),('int4','sparse_wam')]]
results=[]
for name,args in cases:
    start=time.monotonic()
    with (root/(name+'.log')).open('w') as log:
        result=subprocess.run([sys.executable,str(root/args[0]),*args[1:]],stdout=log,stderr=subprocess.STDOUT,timeout=900)
    results.append({'case':name,'returncode':result.returncode,'wall_seconds':time.monotonic()-start})
    (root/'batch.json').write_text(json.dumps(results,indent=2))
    print(results[-1],flush=True)
