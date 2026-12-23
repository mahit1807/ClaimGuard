"""Phase 6 model search. Select candidates solely on fixed validation groups.

The previous delivery and grocery test sets are exploratory comparisons, not
fresh test data. A different category is acquired and evaluated only after
the selected candidate and threshold are frozen. No raw images are exported.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from optimize_fraudbench import QUALITIES,SEED,SIZE,standardize,spectral_features,cnn_extractor,threshold_at_fpr,metrics,HOLDOUT

OUT=Path('outputs/phase6/image')
FB=Path('data/fraudbench')
DEV=Path('data/food101_development')
EXTERNAL=Path('data/food101_external')
BASE=Path('outputs/augmented')
SOURCES=('efficientnet_b0','frequency','resnet50','convnext_tiny')

def read_csv(path):
    with path.open(encoding='utf-8') as f:return list(csv.DictReader(f))

def manifest_digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()

def extract_dataset(rows,root,cache,sources):
    """Cache keyed by manifest and feature source; identical transforms to runtime."""
    import torch
    cache.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    result={}
    for source in sources:
        path=cache/f'{source}-{manifest_digest(rows)[:16]}.npz'
        if path.exists():
            with np.load(path) as data:result[source]={v:data[v] for v in QUALITIES}
            continue
        model,transform=cnn_extractor(source,device) if source!='frequency' else (None,None)
        features={}
        for view,quality in QUALITIES.items():
            chunks=[]
            with torch.inference_mode():
                for start in range(0,len(rows),16):
                    images=[standardize(root/r['file'],quality) for r in rows[start:start+16]]
                    if source=='frequency':
                        chunks.append(np.stack([spectral_features(im) for im in images]))
                    else:
                        chunks.append(model(torch.stack([transform(im) for im in images]).to(device)).cpu().numpy())
            features[view]=np.concatenate(chunks)
        np.savez_compressed(path,**features)
        result[source]=features
        print(root.name,source,features['standard'].shape,flush=True)
    return result

def fit_head(kind,C,X,y):
    if kind=='logistic':
        model=make_pipeline(StandardScaler(),LogisticRegression(C=C,class_weight='balanced',max_iter=1500,random_state=SEED))
    elif kind=='extra_trees':
        model=ExtraTreesClassifier(n_estimators=200,max_depth=9,min_samples_leaf=C,max_features=.5,class_weight='balanced',random_state=SEED,n_jobs=4)
    elif kind=='hist_gradient':
        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=C,learning_rate=.06,l2_regularization=3,class_weight='balanced',random_state=SEED)
    else:raise ValueError(kind)
    return model.fit(X,y)

def combine(data,sources,view,mask=None):
    x=np.concatenate([data[s][view] for s in sources],axis=1)
    return x if mask is None else x[mask]

def threshold_for(y,vs,cond,vr):
    # Same one-sided 5% validation FPR constraints in both views and domains.
    # Also cap false flags among damaged genuine photos at 10% per view.
    return max([threshold_at_fpr(y,vs[v]) for v in QUALITIES]+[threshold_at_fpr(np.zeros(len(vr[v]),dtype=int),vr[v]) for v in QUALITIES]+
               [threshold_at_fpr(np.zeros((cond=='Negative').sum(),dtype=int),vs[v][cond=='Negative'],.1) for v in QUALITIES])

def evalu(head,sources,features,rows,threshold):
    y=np.asarray([int(r.get('label',0)) for r in rows]);cond=np.asarray([r.get('condition','real') for r in rows]);gen=np.asarray([r.get('generator','camera') for r in rows])
    report={}
    for v in QUALITIES:
        s=head.predict_proba(combine(features,sources,v))[:,1]
        report[v]=metrics(y,s,threshold)
        if np.any(cond=='Negative'):report[v]['damaged_genuine_fpr']=float((s[cond=='Negative']>=threshold).mean())
        if np.any(gen==HOLDOUT):report[v]['unseen_generator_recall']=float((s[gen==HOLDOUT]>=threshold).mean())
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);p.add_argument('--evaluate-frozen',action='store_true');a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    rows=[r for r in read_csv(Path('outputs/fraudbench/split.csv')) if r['split']!='excluded_holdout']
    dev=read_csv(DEV/'manifest.csv')
    ext=read_csv(EXTERNAL/'manifest.csv')
    assert not ({r['sha256'] for r in dev}&{r['sha256'] for r in ext})
    y=np.asarray([int(r['label']) for r in rows]);sp=np.asarray([r['split'] for r in rows]);cond=np.asarray([r['condition'] for r in rows])
    rs=np.asarray([r['split'] for r in dev]);tr=sp=='train';va=sp=='val';te=sp=='test';rt=rs=='train';rv=rs=='val'
    assert not ({r['cluster'] for r in rows if r['split']=='train'} & {r['cluster'] for r in rows if r['split']!='train'})
    fb={}
    for source in SOURCES:
        path=FB/'optimized_features'/f'{source}.npz'
        if path.exists():
            with np.load(path) as data:fb[source]={v:data[v] for v in QUALITIES}
            assert all(len(x)==len(rows) for x in fb[source].values())
        else:fb[source]=extract_dataset(rows,FB,FB/'phase6_features',[source])[source]
    if a.evaluate_frozen:
        report=json.loads((out/'selection.json').read_text());head=joblib.load(out/'classifier.joblib');selected=report['selected']
        evaluate_frozen(out,rows,fb,te,ext,report,head,selected);return
    df=extract_dataset(dev,DEV,DEV/'phase6_features',SOURCES)
    candidates=[]
    spec_list=[('efficientnet',('efficientnet_b0',)),('frequency',('frequency',)),('efficientnet_frequency',('efficientnet_b0','frequency')),('resnet_frequency',('resnet50','frequency')),('convnext_frequency',('convnext_tiny','frequency')),('all',SOURCES)]
    baseline_spec=json.loads((BASE/'model_spec.json').read_text())
    baseline=joblib.load(BASE/'classifier.joblib')
    def assess(name,head,sources,parameter=None,fixed_threshold=None):
        vs={v:head.predict_proba(combine(fb,sources,v,va))[:,1] for v in QUALITIES}
        vr={v:head.predict_proba(combine(df,sources,v,rv))[:,1] for v in QUALITIES}
        t=threshold_for(y[va],vs,cond[va],vr) if fixed_threshold is None else fixed_threshold
        vm={v:metrics(y[va],vs[v],t) for v in QUALITIES}
        real={v:float((vr[v]>=t).mean()) for v in QUALITIES}
        damaged={v:float((vs[v][cond[va]=='Negative']>=t).mean()) for v in QUALITIES}
        key=(min(m['recall'] for m in vm.values()),sum(m['auc'] for m in vm.values())/len(vm))
        eligible=max(m['false_positive_rate'] for m in vm.values())<=.05+1e-10 and max(real.values())<=.05+1e-10 and max(damaged.values())<=.1+1e-10
        entry={'name':name,'sources':list(sources),'parameter':parameter,'threshold':t,'validation':vm,'food101_validation_fpr':real,'damaged_genuine_validation_fpr':damaged,'objective':list(key),'eligible':bool(eligible)}
        candidates.append((key,head,entry))
        print(name,parameter,'recall',round(key[0],3),'AUC',round(key[1],3),'eligible',eligible,flush=True)
    # Incumbent competes at its original threshold, and at a threshold constrained the same way.
    assess('incumbent_original',baseline,('efficientnet_b0',),fixed_threshold=baseline_spec['threshold'])
    assess('incumbent_retuned',baseline,('efficientnet_b0',))
    for name,sources in spec_list:
        X=np.concatenate([np.concatenate([combine(fb,sources,v,tr),combine(df,sources,v,rt)]) for v in QUALITIES])
        labels=np.tile(np.r_[y[tr],np.zeros(rt.sum(),dtype=int)],len(QUALITIES))
        for c in (.001,.01,.1):assess(name+'_logistic',fit_head('logistic',c,X,labels),sources,c)
        if name in ('frequency','efficientnet_frequency','all'):
            for leaf in (3,8):assess(name+'_extra_trees',fit_head('extra_trees',leaf,X,labels),sources,leaf)
        if name=='frequency':
            for leaves in (7,15):assess(name+'_hist_gradient',fit_head('hist_gradient',leaves,X,labels),sources,leaves)
    _,head,selected=max((item for item in candidates if item[2]['eligible']),key=lambda item:item[0])
    report={'method':'Texture/CNN feature comparison; fixed validation selection, no test fitting.',
            'selection_rule':'Maximum worst-view recall subject to <=5% FPR in both validation domains and <=10% damaged genuine FPR; tie-break mean validation AUROC.',
            'data':{'fraudbench_train':int(tr.sum()),'fraudbench_validation':int(va.sum()),'fraudbench_test':int(te.sum()),'food101_train':int(rt.sum()),'food101_validation':int(rv.sum())},
            'selected':selected,'candidates':[entry for _,_,entry in candidates],'warning':'Exploratory selection using previously developed datasets. Do not use for refund decisions.'}
    joblib.dump(head,out/'classifier.joblib')
    spec={'name':selected['name'],'feature_sources':selected['sources'],'threshold':selected['threshold'],'quality':QUALITIES['standard'],'size':SIZE,'warning':'Experimental candidate. No refund decisions.'}
    (out/'model_spec.json').write_text(json.dumps(spec,indent=2));(out/'selection.json').write_text(json.dumps(report,indent=2))
    print('FROZEN',spec,flush=True)
    evaluate_frozen(out,rows,fb,te,ext,report,head,selected)

def evaluate_frozen(out,rows,fb,te,ext,report,head,selected):
    # Only after freezing the selected model, evaluate existing test and genuine external set.
    baseline_spec=json.loads((BASE/'model_spec.json').read_text())
    baseline=joblib.load(BASE/'classifier.joblib')
    test=[r for r in rows if r['split']=='test']
    test_features={n:{v:fb[n][v][te] for v in QUALITIES} for n in SOURCES}
    sources=tuple(selected['sources'])
    external_features=extract_dataset(ext,EXTERNAL,EXTERNAL/'phase6_features',tuple(sorted(set(sources)|{'efficientnet_b0'})))
    evaluations={}
    for name,h,src,t in [('incumbent',baseline,('efficientnet_b0',),baseline_spec['threshold']),('candidate',head,sources,selected['threshold'])]:
        evaluations[name]={'delivery_test':evalu(h,src,test_features,test,t),'food101_external':evalu(h,src,external_features,[r|{'label':0,'condition':'real','generator':'camera'} for r in ext],t)}
    report['exploratory_evaluation']=evaluations
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(evaluations,indent=2),flush=True)
if __name__=='__main__':main()
