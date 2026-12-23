"""Locked new-category stress test on FraudBench hotel-review images.

Samples from the pinned repository inventory. This is a domain-shift test,
not independent validation on actual food-delivery refunds. Fit nothing.
"""
import argparse,csv,json,random,hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from acquire_fraudbench import download,REVISION,API
from urllib.request import urlopen
from optimize_fraudbench import QUALITIES,metrics
from improve_image_model import extract_dataset,combine,read_csv
from sklearn.metrics import roc_auc_score
import joblib

CATEGORY='Hotels & Accommodations'
ROOT=Path('data/phase6_hotel_holdout')
OUT=Path('outputs/phase6/image')
SEED=606
def acquire(root):
    root.mkdir(parents=True,exist_ok=True);(root/'images').mkdir(exist_ok=True)
    index_file=Path('data/fraudbench/repo_index.json')
    if index_file.exists():index=json.loads(index_file.read_text())
    else:
        with urlopen(API,timeout=45) as response:payload=json.load(response)
        index={'revision':REVISION,'files':[item['rfilename'] for item in payload['siblings']]}
        index_file.parent.mkdir(parents=True,exist_ok=True)
        index_file.write_text(json.dumps(index,indent=2))
    assert index['revision']==REVISION
    by=defaultdict(lambda:defaultdict(list))
    for p in index['files']:
        parts=p.split('/')
        if parts[0]!=CATEGORY or Path(p).suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):continue
        c=parts[1];g=parts[2] if c=='DeepFake' else 'camera'
        if c not in ('Positive','Negative','DeepFake'):continue
        by[(c,g)][parts[-2]].append(p)
    rng=random.Random(SEED);chosen=[]
    for (c,g),groups in sorted(by.items()):
        n=8 if c=='DeepFake' else 20
        selected=rng.sample(sorted(groups),n)
        for group in selected:
            p=rng.choice(sorted(groups[group]))
            chosen.append({'file':'images/'+hashlib.sha256(p.encode()).hexdigest()[:20]+Path(p).suffix.lower(),'source_path':p,
                           'group':('negative/' if c=='Negative' else 'positive/')+group,'label':int(c=='DeepFake'),'condition':c,'generator':g})
    # Plan recorded before fetching or evaluating any scores.
    (root/'selection.json').write_text(json.dumps({'category':CATEGORY,'seed':SEED,'revision':REVISION,'rows':chosen},indent=2))
    with ThreadPoolExecutor(max_workers=12) as pool:
        results=list(pool.map(lambda r:download(root,r),chosen))
    errors=[error for _,error in results if error]
    if errors:raise RuntimeError(f'{len(errors)}/{len(chosen)} downloads failed; no evaluation. First: {errors[0]}')
    rows=[r for r,e in results]
    assert len(rows)==88 and len({r['pixel_sha256'] for r in rows})==len(rows)
    for other in ('data/fraudbench/manifest.csv','data/grocery_holdout/manifest.csv'):
        previous=read_csv(Path(other))
        assert not ({r['pixel_sha256'] for r in rows}&{r['pixel_sha256'] for r in previous})
    with (root/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(f'Locked new-category sample: {len(rows)} images',flush=True)

def evaluate(root,out):
    rows=read_csv(root/'manifest.csv')
    models={}
    for name,path in [('incumbent',Path('outputs/augmented')),('candidate',out)]:
        spec=json.loads((path/'model_spec.json').read_text());models[name]=(spec,joblib.load(path/'classifier.joblib'))
    sources=tuple(sorted({s for spec,h in models.values() for s in spec['feature_sources']}))
    ft=extract_dataset(rows,root,root/'phase6_features',sources)
    y=np.asarray([int(r['label']) for r in rows]);cond=np.asarray([r['condition'] for r in rows]);group=np.asarray([r['group'] for r in rows]);gen=np.asarray([r['generator'] for r in rows])
    unique=np.unique(group);rng=np.random.default_rng(SEED)
    bootstrap=[]
    for _ in range(1000):
        sample=rng.choice(unique,size=len(unique),replace=True)
        idx=np.concatenate([np.flatnonzero(group==g) for g in sample])
        if len(set(y[idx]))==2:bootstrap.append(idx)
    scores=[]
    report={'category':CATEGORY,'seed':SEED,'count':len(rows),'review_groups':len(unique),'genuine':int((y==0).sum()),'manipulated':int(y.sum()),
            'test_scope':'New category, same source benchmark; not independent production evidence. Intervals cluster-resample review groups, not individual images.',
            'models':{}}
    for name,(spec,head) in models.items():
        results={}
        for v in QUALITIES:
            score=head.predict_proba(combine(ft,spec['feature_sources'],v))[:,1];t=spec['threshold']
            m=metrics(y,score,t)
            m['damaged_genuine_fpr']=float((score[cond=='Negative']>=t).mean())
            m['unseen_generator_recall']=float((score[gen=='wan2.7-image-pro']>=t).mean())
            aucs=[roc_auc_score(y[ix],score[ix]) for ix in bootstrap]
            m['cluster_bootstrap_auc_95pct']=[float(n) for n in np.quantile(aucs,[.025,.975])]
            results[v]=m
            for row,s in zip(rows,score):scores.append({'model':name,'view':v,'file':row['file'],'group':row['group'],'condition':row['condition'],'generator':row['generator'],'label':row['label'],'score':float(s),'flag':int(s>=t)})
        report['models'][name]={'spec':spec,'views':results}
    (out/'fresh_category_holdout.json').write_text(json.dumps(report,indent=2))
    with (out/'fresh_category_scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(scores[0]));w.writeheader();w.writerows(scores)
    # Manifest, not image files, goes into deliverable.
    (out/'fresh_holdout_manifest.csv').write_bytes((root/'manifest.csv').read_bytes())
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['acquire','evaluate']);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args();acquire(a.root) if a.action=='acquire' else evaluate(a.root,a.out)
