"""Repackage the verified Orin handoff with an existing local Week 3 site.

Requires the pinned private handoff and the operator's existing launcher snapshot.
The archive is for local staging only. No model weights or recordings are bundled.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
from pathlib import Path as P
import subprocess
import sys
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=P, required=True)
    parser.add_argument("--site", type=P, required=True, help="Trusted local Week 3 site directory")
    parser.add_argument("--out", type=P, required=True, help="New local output directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Python assertions must be enabled")
    return args


if __name__ == "__main__":
    args = main()
    src, root = args.site, args.out
    root.mkdir(mode=0o700, parents=True)
    z = args.handoff.read_bytes()
    assert hashlib.sha256(z).hexdigest()=='0b532503f2546bf46f06e74b2c5a8ef20b9ef5739aa03cff52cf79ab8de070d6'
    f=zipfile.ZipFile(io.BytesIO(z))
    prefix=next(n[:-len('SHA256SUMS')] for n in f.namelist() if n.endswith('SHA256SUMS'))
    wheel=next(n for n in f.namelist() if n.endswith('.whl'))
    w=zipfile.ZipFile(io.BytesIO(f.read(wheel)))


    H=lambda b:hashlib.sha256(b).hexdigest()
    for row in f.read(prefix+'SHA256SUMS').decode().splitlines():
        digest,rel=row.split('  ',1)
        assert H(f.read(prefix+rel))==digest,rel
    wheel_sha=H(f.read(wheel))
    assert wheel_sha=='da285af6f0c74c2720c10cfbf3521ed19567d7d4aa01f3de68ef6130f05cbc63'


    q=root/'release'
    q.mkdir()
    tasks=['cup_20','zipper_20','charger_20']
    files={}
    def put(n,b):
        assert not P(n).is_absolute() and '..' not in P(n).parts
        files[n]=b if isinstance(b,bytes) else b.encode()
    def change(t,x,y,num=1):
        assert t.count(x)==num,(x,t.count(x))
        return t.replace(x,y)
    for n in w.namelist():
        if n.endswith('/'):continue
        put('python/'+n,w.read(n))
    for n in ['image.id','weights.json','template.json','check-schedule.py','offline_policy.py','status.sh']:
        put(n,(src/n).read_bytes())
    for rel in ['deployment-source.json','streaming.json','loop/remote_control.py',
                'loop/spacedreamer_runtime.py','loop/vda_stream.py']:
        put('overlay/'+rel,(src/'overlay'/rel).read_bytes())
    weights=json.loads(files['weights.json'])
    table={r['task']:r for r in csv.DictReader(io.StringIO(f.read(prefix+'results/offline.csv').decode()))}
    for task in tasks:
        m=weights[task]
        assert table[m['task']]['calibration_sha256']==m['sha256']
        assert m['modules']==60 and m['observations']==32
        put('profiles/'+task+'.json',f.read(prefix+'profiles/'+m['task']+'-fused.json'))
    def source(name):
        return (src/name).read_text(encoding='utf8')
    p=source('profiles.py')
    p=change(p,'    if sparse:\n',"""    fused = mode=='combined'
    if fused and rope!='on':
        raise ValueError('Week 4 combined requires the fused sparse path')
    if fused:
        p['reuse'] = dict(name='sparse_wam',parameters=dict(keep=48,fused_sparse=True,fused_ffn='both'))
    elif sparse:
""")
    p=change(p,"    tag = dict(engine='qi',",f"""    tag = dict(week=4, wheel_sha256='{wheel_sha}',
               fused_sparse=fused, fused_ffn='both' if fused else 'none', engine='qi',""")
    put('profiles.py',p)
    op=source('options.sh')
    op=change(op,'backend=eager',"""# The week-four combined profile always includes the fused sparse and FFN kernels.
if [[ $QI_MODE == combined ]]; then QI_ROPE=on; fi
backend=eager""")
    put('options.sh',op)
    p=source('policy.py').replace('week-three','week-four')
    p=change(p,'        # The actual registration',"""        if (bool(pipe.sparse and pipe.sparse.fused_sparse)!=TAG['fused_sparse']
                or (pipe.sparse.fused_ffn if pipe.sparse else 'none')!=TAG['fused_ffn']):
            raise RuntimeError('Week 4 fusion profile mismatch')
        if TAG['fused_sparse']:
            loaded = Path('/proc/self/maps').read_text()
            ext = list((ROOT/'python/qi/kernels').glob('_steer_ops.*.so'))
            if len(ext)!=1 or str(ext[0]) not in loaded:
                raise RuntimeError('Missing site Week 4 native library')
            print(json.dumps(dict(event='qi4_fusions', sparse=True, ffn=pipe.sparse.fused_ffn,
                                  extension=ext[0].name, sha256=sha(ext[0]))),flush=True)
        # The actual registration""")
    put('policy.py',p)
    p=source('identity.py').replace("Qi week 3 profile","Qi week 4 profile")
    p=change(p,' / 4 steps / SDPA',' / 4 steps / SDPA / week 4 / fused_sparse={tag[\'fused_sparse\']} / fused_ffn={tag[\'fused_ffn\']}')
    put('identity.py',p)
    for task in tasks:
        name=task+'/control.sh'
        p=source(name).replace('qi3-','qi4-')
        p=change(p,'echo "FYP console runtime:',"""if [[ $QI_MODE == combined ]]; then
    echo "Qi week 4: fused_sparse=true fused_ffn=both (60 FFN, K=48)"
fi
echo "FYP console runtime:""")
        put(name,p)
    put('session.sh',source('session.sh').replace('qi-week3','qi-week4'))
    p=source('container.sh').replace('/week3','/week4').replace('fyp-qi3-', 'fyp-qi4-')
    p=change(p,'touch "$lock"','test -f "$lock"')
    put('container.sh',p)
    put('depth_check.py',source('depth_check.py').replace('/week3','/week4'))
    p=source('recording-check.sh').replace('qi3-replay','qi4-replay')
    p=change(p,'# Isolated loopback',"""[[ -z $(ss -H -ltn 'sport = :5570') ]] || { echo 'Port 5570 busy'; exit 3; }
# Isolated loopback""")
    put('recording-check.sh',p)
    p=source('replay.py').replace('/week3','/week4')
    p=change(p,"    eager=np.load","""    assert tag['week']==4
    if tag['mode']=='combined':
        assert tag['fused_sparse'] and tag['fused_ffn']=='both'
        assert tag['native_layers']==60 and tag['keep']==48
        assert tag['fused_rope']
    meta.update(week=4,fused_sparse=tag['fused_sparse'],fused_ffn=tag['fused_ffn'],
                ref='same Orin Week 3 combined RoPE' if tag['mode']=='combined' else 'dev Week 3')
    eager=np.load""")
    p=change(p,'        if n==0:',"""        if tag['mode']=='combined':
            # Reference generated by the deployed Week 3 runtime on this same board.
            np.testing.assert_array_equal(acts,expected)
        if n==0:""")
    p=p.replace('dev_exact=','reference_exact=')
    put('replay.py',p)
    put('package.sha256',''.join(H(files[n])+'  '+n+'\n' for n in sorted(files) if n.startswith('python/')))
    verify='''
from profiles import profile,check_package
from pathlib import Path
import json,os
check_package()
os.environ.update(QI_MODE='combined',QI_GRAPH='on',QI_VDA='on-demand',QI_ROPE='on')
for p in Path("profiles").glob("*.json"):
    ref=json.loads(p.read_text())
    cfg,tag=profile(p.stem)
    for field,k in (("model","checkpoint"),("precision","calibration")):
        ref[field][k]=cfg[field][k]
    assert ref==cfg,(ref,cfg)
    print(p.stem,tag['precision'],tag['profile_sha256'])
'''
    put('verify-profiles.py',verify)
    put('files.sha256',''.join(H(files[n])+'  '+n+'\n' for n in sorted(files)))
    for n,data in files.items():
        if n.endswith('.py'):ast.parse(data.decode())
        target=q/n
        target.parent.mkdir(exist_ok=True,parents=True)
        target.write_bytes(data)
    subprocess.run([sys.executable,'-B','verify-profiles.py'],cwd=q,check=True)
    target=root/'qi4-wo8N-site.zip'
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as out:
        for n in sorted(files):
            info=zipfile.ZipInfo(n,(2026,12,24,16,0,0))
            out.writestr(info,files[n],compress_type=zipfile.ZIP_DEFLATED)
    print(target,target.stat().st_size,H(target.read_bytes()))
