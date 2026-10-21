import hashlib,json,sys,zipfile
from pathlib import Path
wheel=Path(sys.argv[1])
with zipfile.ZipFile(wheel) as archive:
    manifest=json.loads(archive.read('qi/_vendor/SOURCES.json'))
    names=set(archive.namelist())
    bad=[]
    for relative,digest in manifest['sha256'].items():
        name='qi/_vendor/'+relative
        if name not in names or hashlib.sha256(archive.read(name)).hexdigest()!=digest:
            bad.append(relative)
report={'wheel':str(wheel),'sha256':hashlib.sha256(wheel.read_bytes()).hexdigest(),
        'manifest_files_checked':len(manifest['sha256']),'missing_or_mismatched':bad}
print(json.dumps(report,indent=2))
assert not bad
