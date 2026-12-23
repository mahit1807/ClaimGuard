"""Download the food-delivery image subset from the public FraudBench release."""
import argparse
import hashlib
import json
import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
from PIL import Image

DATASET = 'TristanYan/FraudBench'
REVISION = '27d94c1a4c4b087845f8a8e916473cdd6a5c6011'
CATEGORY = 'Delivery, Pickup & Dine-Out'
API = f'https://huggingface.co/api/datasets/{DATASET}/revision/{REVISION}'
BASE = f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/'

def inventory():
    with urlopen(API, timeout=45) as r:
        files = json.load(r)['siblings']
    rows=[]
    for entry in sorted(files,key=lambda e:e['rfilename']):
        path=entry['rfilename']
        parts=path.split('/')
        if parts[0]!=CATEGORY or Path(path).suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):
            continue
        typ=parts[1]
        if typ not in ('Positive','Negative','DeepFake'):
            continue
        gen=parts[2] if typ=='DeepFake' else 'camera'
        review=parts[-2]
        group=('negative' if typ=='Negative' else 'positive')+'/'+review
        k=hashlib.sha256(path.encode()).hexdigest()[:20]
        rows.append(dict(file=f'images/{k}{Path(path).suffix.lower()}',source_path=path,
                         group=group,label=int(typ=='DeepFake'),condition=typ,generator=gen))
    if len(rows)!=800:
        raise RuntimeError(f'Unexpected image inventory size {len(rows)}')
    return rows

def download(root,row):
    target=root/row['file']
    for attempt in range(3):
        try:
            if not target.exists():
                with urlopen(BASE+quote(row['source_path'],safe='/'),timeout=60) as r:
                    blob=r.read(35_000_001)
                if len(blob)>35_000_000:
                    raise ValueError('File above size limit')
                with Image.open(io.BytesIO(blob)) as im:
                    im.verify()
                temp=target.with_suffix('.tmp')
                temp.write_bytes(blob)
                temp.replace(target)
            with Image.open(target) as im:
                im.load()
                digest=hashlib.sha256(str(im.size).encode()+im.convert('RGB').tobytes()).hexdigest()
                width,height=im.size
            return dict(row,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                        pixel_sha256=digest,width=width,height=height),None
        except Exception as e:
            error=str(e)
            if attempt<2: time.sleep(1+attempt)
    return None,dict(file=row['file'],error=error)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/fraudbench'))
    p.add_argument('--workers',type=int,default=12)
    a=p.parse_args()
    a.root.mkdir(parents=True,exist_ok=True)
    (a.root/'images').mkdir(exist_ok=True)
    rows=inventory()
    # Prioritize a representative mix across groups and generators.
    from random import Random
    Random(42).shuffle(rows)
    ok,errors=[],[]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futures=[ex.submit(download,a.root,row) for row in rows]
        for i,f in enumerate(as_completed(futures),1):
            row,error=f.result()
            if row: ok.append(row)
            else: errors.append(error)
            if i%20==0 or i==len(rows):
                print(f'{i}/{len(rows)} complete; valid={len(ok)} failed={len(errors)}',flush=True)
                write_manifest(a.root,ok,errors)
    if errors: raise SystemExit('Incomplete acquisition; rerun to resume')

def write_manifest(root,rows,errors):
    if rows:
        with (root/'manifest.tmp').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(sorted(rows,key=lambda r:r['source_path']))
        (root/'manifest.tmp').replace(root/'manifest.csv')
    (root/'download_errors.json').write_text(json.dumps(errors,indent=2))

if __name__=='__main__':main()
