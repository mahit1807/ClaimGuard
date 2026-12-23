"""Independent real-food-photo false-positive check (never used to fit or select a model)."""
import argparse,csv,json,hashlib,io,random,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
from PIL import Image

DATASET='ethz/food101'
TOTAL=25250
SEED=73

def fetch_json(url):
    with urlopen(url,timeout=40) as f:return json.load(f)

def acquire(root):
    root.mkdir(parents=True,exist_ok=True)
    (root/'images').mkdir(exist_ok=True)
    rng=random.Random(SEED)
    # Select 12 disjoint evenly spaced segments and 5 consecutive rows in each.
    segments=12
    starts=[rng.randrange(i*TOTAL//segments,(i+1)*TOTAL//segments-5) for i in range(segments)]
    def batch(start):
        url='https://datasets-server.huggingface.co/rows?'+urlencode(dict(dataset=DATASET,config='default',split='validation',offset=start,length=5))
        for attempt in range(3):
            try:
                obj=fetch_json(url);out=[]
                if len(obj['rows'])!=5:raise ValueError('Incomplete batch')
                for row in obj['rows']:
                    r=row['row'];i=row['row_idx'];p=root/'images'/f'{i}.jpg'
                    if not p.exists():
                        with urlopen(r['image']['src'],timeout=40) as f:blob=f.read(5_000_001)
                        if len(blob)>5_000_000:raise ValueError('Image too large')
                        with Image.open(io.BytesIO(blob)) as im:im.verify()
                        p.write_bytes(blob)
                    with Image.open(p) as im:im.load()
                    out.append(dict(row_id=i,file=f'images/{i}.jpg',label=r['label'],sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
                return out
            except Exception:
                if attempt==2:raise
                time.sleep(2+attempt)
    with ThreadPoolExecutor(6) as pool:rows=[r for group in pool.map(batch,starts) for r in group]
    with (root/'manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'Acquired {len(rows)} Food-101 real photo examples across {len(set(r["label"] for r in rows))} categories.')

def evaluate(root,artifacts):
    from infer_optimized import ImageSignal
    from optimize_fraudbench import standardize
    with (root/'manifest.csv').open() as f:rows=list(csv.DictReader(f))
    s=ImageSignal(artifacts); scores=[]
    for i in range(0,len(rows),8):
        scores.extend(s.score([standardize(root/r['file'],s.spec['quality']) for r in rows[i:i+8]]).tolist())
    threshold=s.spec['threshold']
    result={'source':DATASET,'split':'validation','n':len(rows),'distinct_food_labels':len({r['label'] for r in rows}),
            'selected_model':s.spec['name'],'threshold':threshold,'false_flags':sum(x>=threshold for x in scores),
            'false_flag_rate':sum(x>=threshold for x in scores)/len(scores),
            'warning':'Small sample of source-labelled genuine food photos, not actual refund evidence or a representative production sample. No external AI images.'}
    (artifacts/'food101_external.json').write_text(json.dumps(result,indent=2))
    with (artifacts/'food101_scores.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['row_id','food_label','sha256','score','flag'])
        for row,x in zip(rows,scores):w.writerow([row['row_id'],row['label'],row['sha256'],x,int(x>=threshold)])
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/food101_external'))
    p.add_argument('--artifacts',type=Path,default=Path('outputs/optimized'))
    p.add_argument('action',choices=['acquire','evaluate'])
    a=p.parse_args()
    if a.action=='acquire':acquire(a.root)
    else:evaluate(a.root,a.artifacts)
if __name__=='__main__':main()
