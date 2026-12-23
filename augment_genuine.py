"""Train and validate an EfficientNet head with additional genuine Food-101 training photos.

Uses a separate Food-101 train-split sample. The original external validation sample
is never used to choose C, threshold, or fit. It is reused only as a diagnostic.
"""
import argparse,csv,json,hashlib,io,random,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
from PIL import Image
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import joblib
from optimize_fraudbench import standardize, threshold_at_fpr, metrics, cnn_extractor, QUALITIES, SEED, HOLDOUT

DATASET='ethz/food101'
TOTAL=75750

def acquire(root):
    root.mkdir(exist_ok=True,parents=True)
    (root/'images').mkdir(exist_ok=True)
    rng=random.Random(105)
    groups=20
    starts=[rng.randrange(i*TOTAL//groups,(i+1)*TOTAL//groups-8) for i in range(groups)]
    val_groups=set(rng.sample(range(groups),5))
    def batch(task):
        group,start=task
        url='https://datasets-server.huggingface.co/rows?'+urlencode(dict(dataset=DATASET,config='default',split='train',offset=start,length=8))
        for attempt in range(3):
            try:
                with urlopen(url,timeout=40) as f: obj=json.load(f)
                if len(obj['rows'])!=8:raise ValueError('Incomplete batch')
                out=[]
                for row in obj['rows']:
                    r=row['row'];i=row['row_idx'];p=root/'images'/f'{i}.jpg'
                    if not p.exists():
                        with urlopen(r['image']['src'],timeout=40) as f:blob=f.read(5_000_001)
                        if len(blob)>5_000_000:raise ValueError('Image too large')
                        with Image.open(io.BytesIO(blob)) as im:im.verify()
                        p.write_bytes(blob)
                    with Image.open(p) as im:im.load()
                    out.append(dict(row_id=i,file=f'images/{i}.jpg',food_label=r['label'],group=group,
                                    split='val' if group in val_groups else 'train',
                                    sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
                return out
            except Exception:
                if attempt==2:raise
                time.sleep(2+attempt)
    with ThreadPoolExecutor(8) as pool:
        rows=[r for group in pool.map(batch,enumerate(starts)) for r in group]
    if len({r['sha256'] for r in rows})!=len(rows):raise ValueError('Duplicate Food101 images')
    with (root/'manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'Acquired {len(rows)} real photo examples: 120 train, 40 validation',flush=True)

def read_csv(p):
    with p.open(encoding='utf-8') as f:return list(csv.DictReader(f))

def train(root,fbroot,baseline,external,out):
    import torch
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out.mkdir(exist_ok=True,parents=True)
    real=read_csv(root/'manifest.csv')
    ext=read_csv(external/'manifest.csv')
    rows=[r for r in read_csv(Path('outputs/fraudbench/split.csv')) if r['split']!='excluded_holdout']
    if {r['sha256'] for r in real}&{r['sha256'] for r in ext}:raise ValueError('External overlap')
    if {r['sha256'] for r in real}&{r['sha256'] for r in rows}:raise ValueError('FraudBench overlap')
    model,transform=cnn_extractor('efficientnet_b0',device)
    def extract(data,where):
        result={}
        with torch.inference_mode():
            for v,q in QUALITIES.items():
                chunks=[]
                for start in range(0,len(data),16):
                    b=torch.stack([transform(standardize(where/r['file'],q)) for r in data[start:start+16]])
                    chunks.append(model(b.to(device)).cpu().numpy())
                result[v]=np.concatenate(chunks)
        return result
    realfeat=extract(real,root); extfeat=extract(ext,external)
    with np.load(fbroot/'optimized_features'/'efficientnet_b0.npz') as f:
        fb={v:f[v] for v in QUALITIES}
    y=np.asarray([int(r['label']) for r in rows])
    split=np.asarray([r['split'] for r in rows])
    gen=np.asarray([r['generator'] for r in rows])
    cond=np.asarray([r['condition'] for r in rows])
    rs=np.asarray([r['split'] for r in real])
    train=split=='train';val=split=='val';test=split=='test'
    rtrain=rs=='train';rval=rs=='val'
    # Use one common threshold meeting the target on each genuine validation domain/view.
    options=[]
    for C in (.001,.01,.1,1):
        x=np.concatenate([np.concatenate([fb[v][train],realfeat[v][rtrain]]) for v in QUALITIES])
        yy=np.tile(np.r_[y[train],np.zeros(rtrain.sum(),dtype=int)],len(QUALITIES))
        head=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=1500,class_weight='balanced',random_state=SEED))
        head.fit(x,yy)
        vs={v:head.predict_proba(fb[v][val])[:,1] for v in QUALITIES}
        vr={v:head.predict_proba(realfeat[v][rval])[:,1] for v in QUALITIES}
        t=max([threshold_at_fpr(y[val],vs[v]) for v in QUALITIES]+[threshold_at_fpr(np.zeros(len(vr[v]),dtype=int),vr[v]) for v in QUALITIES])
        vm={v:metrics(y[val],vs[v],t) for v in QUALITIES}
        key=(min(m['recall'] for m in vm.values()),sum(m['auc'] for m in vm.values())/len(vm))
        options.append((key,C,head,t,vm,{v:float((vr[v]>=t).mean()) for v in QUALITIES}))
    key,C,head,t,vm,vmr=max(options,key=lambda r:r[0])
    def evaluate(head,threshold):
        report={}
        for v in QUALITIES:
            fs=head.predict_proba(fb[v][test])[:,1]
            es=head.predict_proba(extfeat[v])[:,1]
            rv=head.predict_proba(realfeat[v][rval])[:,1]
            m=metrics(y[test],fs,threshold)
            m['damaged_genuine_fpr']=float((fs[cond[test]=='Negative']>=threshold).mean())
            m['unseen_generator_recall']=float((fs[gen[test]==HOLDOUT]>=threshold).mean())
            report[v]={'fraudbench_test':m,'food101_external_false_flags':int((es>=threshold).sum()),
                       'food101_external_count':len(es),'food101_external_fpr':float((es>=threshold).mean()),
                       'new_food101_validation_fpr':float((rv>=threshold).mean())}
        return report
    prev_head=joblib.load(baseline/'classifier.joblib')
    prev_t=json.loads((baseline/'model_spec.json').read_text())['threshold']
    result={'method':'Frozen EfficientNet-B0 + class-balanced logistic regression with additional real food photos',
            'food101_additional_train':int(rtrain.sum()),'food101_additional_validation':int(rval.sum()),
            'fraudbench_train':int(train.sum()),'fraudbench_validation':int(val.sum()),'fraudbench_test':int(test.sum()),
            'C':C,'threshold':t,'validation_fraudbench':vm,'validation_food101_fpr':vmr,
            'validation_objective':{'minimum_recall':key[0],'mean_auc':key[1]},
            'previous_model':evaluate(prev_head,prev_t),'augmented_model':evaluate(head,t),
            'warning':'Exploratory comparison, since FraudBench test and Food101 external outcomes motivated this follow-up. A new locked test set is required for final validation.'}
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    spec={'name':'efficientnet_b0_augmented_genuine','feature_sources':['efficientnet_b0'],'threshold':t,
          'quality':QUALITIES['standard'],'size':320,'warning':'Research only. No refund decision.'}
    (out/'model_spec.json').write_text(json.dumps(spec,indent=2))
    joblib.dump(head,out/'classifier.joblib')
    with (out/'food101_development_manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(real[0]));w.writeheader();w.writerows(real)
    print(json.dumps(result,indent=2))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['acquire','train'])
    p.add_argument('--root',type=Path,default=Path('data/food101_development'))
    a=p.parse_args()
    if a.action=='acquire':acquire(a.root)
    else:train(a.root,Path('data/fraudbench'),Path('outputs/optimized'),Path('data/food101_external'),Path('outputs/augmented'))
if __name__=='__main__':main()
