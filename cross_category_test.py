"""Predeclared held-out Grocery & Gourmet Food category diagnostic; never fit models here."""
import argparse,csv,io,json,random,hashlib
from urllib.request import urlopen
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from acquire_fraudbench import API, download
from optimize_fraudbench import standardize,metrics,HOLDOUT
import numpy as np

CATEGORY='Grocery & Gourmet Food'
SEED=206

def acquire(root):
    root.mkdir(parents=True,exist_ok=True)
    (root/'images').mkdir(exist_ok=True)
    with urlopen(API,timeout=45) as f:index=json.load(f)
    groups=defaultdict(list)
    for i in index['siblings']:
        p=i['rfilename'];parts=p.split('/')
        if parts[0]!=CATEGORY or Path(p).suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):continue
        condition=parts[1]
        gen=parts[2] if condition=='DeepFake' else 'camera'
        groups[(condition,gen)].append(p)
    rng=random.Random(SEED)
    rows=[]
    for (condition,gen),files in sorted(groups.items()):
        n=6 if condition=='DeepFake' else 20
        # Select from distinct review folders first; this avoids repeated near-identical review shots.
        byreview=defaultdict(list)
        for p in sorted(files):byreview[p.split('/')[-2]].append(p)
        keys=sorted(byreview);rng.shuffle(keys)
        chosen=[rng.choice(byreview[k]) for k in keys[:n]]
        if len(chosen)<n:
            chosen+=rng.sample(sorted(set(files)-set(chosen)),n-len(chosen))
        for p in chosen:
            rows.append(dict(file='images/'+hashlib.sha256(p.encode()).hexdigest()[:20]+Path(p).suffix.lower(),
                             source_path=p,group=p.split('/')[-2],label=int(condition=='DeepFake'),
                             condition=condition,generator=gen))
    with ThreadPoolExecutor(max_workers=16) as pool:
        results=list(pool.map(lambda r:download(root,r),rows))
    errors=[e for r,e in results if e]
    if errors:raise RuntimeError(f'{len(errors)} downloads failed')
    ok=[r for r,e in results]
    with (root/'manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(ok[0]));w.writeheader();w.writerows(ok)
    print(f'Locked category sample: {len(ok)} images',flush=True)

def evaluate(root,artifacts,out):
    from infer_optimized import ImageSignal
    with (root/'manifest.csv').open() as f: rows=list(csv.DictReader(f))
    signal=ImageSignal(artifacts)
    scores=[]
    for start in range(0,len(rows),8):
        scores.extend(signal.score([standardize(root/r['file'], signal.spec['quality']) for r in rows[start:start+8]]).tolist())
    y=np.asarray([int(r['label']) for r in rows])
    score=np.asarray(scores)
    threshold=signal.spec['threshold']
    cond=np.asarray([r['condition'] for r in rows]);gen=np.asarray([r['generator'] for r in rows])
    result={'category':CATEGORY,'selected_model':signal.spec['name'],'threshold':threshold,
            'seed':SEED,'metrics':metrics(y,score,threshold),
            'genuine_damaged_fpr':float((score[cond=='Negative']>=threshold).mean()),
            'unseen_generator_recall':float((score[gen==HOLDOUT]>=threshold).mean()),
            'warning':'Small held-out category from the same benchmark; not an independent production validation.'}
    out.mkdir(parents=True,exist_ok=True)
    (out/'cross_category_test.json').write_text(json.dumps(result,indent=2))
    with (out/'cross_category_scores.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['file','source_path','condition','generator','label','score','flag'])
        for r,s in zip(rows,scores):w.writerow([r['file'],r['source_path'],r['condition'],r['generator'],r['label'],s,int(s>=threshold)])
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['acquire','evaluate'])
    p.add_argument('--root',type=Path,default=Path('data/grocery_holdout'))
    p.add_argument('--artifacts',type=Path,default=Path('outputs/augmented'))
    a=p.parse_args()
    if a.action=='acquire':acquire(a.root)
    else:evaluate(a.root,a.artifacts,a.artifacts)
if __name__=='__main__':main()
