"""Temporal synthetic evaluation, modality ablation and fusion model comparison."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix,precision_score,recall_score,f1_score
from xgboost import XGBClassifier
from claimguard.features import BEHAVIOR,IMAGE,DUP,ALL
from claimguard.risk import raw_score

def metrics(y,score,t):
    y=np.asarray(y);score=np.asarray(score);pred=score>=t
    cm=confusion_matrix(y,pred,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
    return {'n':len(y),'fraud_count':int(y.sum()),'auroc':float(roc_auc_score(y,score)) if len(set(y))>1 else None,
            'average_precision':float(average_precision_score(y,score)) if len(set(y))>1 else None,
            'recall':float(recall_score(y,pred,zero_division=0)),'precision':float(precision_score(y,pred,zero_division=0)),
            'f1':float(f1_score(y,pred,zero_division=0)),
            'false_flag_rate':float(fp/(fp+tn)) if fp+tn else None,
            'confusion_valid_fraud':cm.tolist(),'flagged':int(pred.sum())}

def threshold(y,score,target=.05):
    n=np.sort(np.asarray(score)[np.asarray(y)==0])[::-1]
    return float(np.nextafter(n[int(np.floor(len(n)*target))],np.inf))

def fit(name,kind,cols,train,y):
    if kind=='logistic':
        m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced',C=.1,random_state=42))
    elif kind=='random_forest':
        m=RandomForestClassifier(n_estimators=180,max_depth=7,min_samples_leaf=12,class_weight='balanced',random_state=42,n_jobs=4)
    elif kind=='xgboost':
        weights=(len(y)-y.sum())/y.sum()
        m=XGBClassifier(n_estimators=160,max_depth=3,learning_rate=.055,subsample=.85,colsample_bytree=.85,
                        min_child_weight=5,reg_lambda=4,scale_pos_weight=float(weights),random_state=42,n_jobs=4,tree_method='hist')
    else:raise ValueError(kind)
    m.fit(train[cols],y)
    return {'name':name,'kind':kind,'features':cols,'model':m,'medians':{k:float(train[k].median()) for k in cols}}

def main():
    p=argparse.ArgumentParser();p.add_argument('--features',type=Path,default=Path('outputs/phase4/features.csv'))
    p.add_argument('--out',type=Path,default=Path('outputs/phase4'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    frame=pd.read_csv(a.features)
    train=frame[frame.split=='train'];val=frame[frame.split=='val'];test=frame[frame.split=='test']
    y=train.target;yv=val.target;yt=test.target
    assert train.submitted_at.max()<val.submitted_at.min() and val.submitted_at.max()<test.submitted_at.min()
    candidates={}
    for name,kind,cols in [
       ('image_only','logistic',IMAGE),('duplicate_only','logistic',DUP),
       ('behavior_logistic','logistic',BEHAVIOR),('behavior_xgboost','xgboost',BEHAVIOR),
       ('early_fusion_logistic','logistic',ALL),('early_fusion_random_forest','random_forest',ALL),
       ('early_fusion_xgboost','xgboost',ALL)]:
        candidates[name]=fit(name,kind,cols,train,y);print('Trained',name,flush=True)
    # Late fusion: combine modality scores using nonnegative convex weights selected on validation only.
    parts=[candidates['behavior_xgboost'],candidates['image_only'],candidates['duplicate_only']]
    part_names=['behavior','image','duplicate']
    grid=[]
    for b in range(5):
        for i in range(5-b):
            d=4-b-i;w=[b/4,i/4,d/4]
            if sum(v>0 for v in w)<2:continue
            candidate={'name':'late_fusion','kind':'late','weights':w,'parts':parts,'part_names':part_names}
            score=raw_score(candidate,val);t=threshold(yv,score)
            m=metrics(yv,score,t)
            grid.append(((m['recall'],m['average_precision']),candidate))
    # Preserve the unrestricted fusion as an ablation. For the requested combined
    # engine require every modality to contribute, even when the image model is weak.
    ablation=max(grid,key=lambda z:z[0])[1]
    candidates['late_fusion_ablation']=dict(ablation,name='late_fusion_ablation')
    full_grid=[z for z in grid if all(w>0 for w in z[1]['weights'])]
    candidates['late_fusion']=max(full_grid,key=lambda z:z[0])[1]
    scored={}
    for name,bundle in candidates.items():
        s=raw_score(bundle,val);t=threshold(yv,s);vm=metrics(yv,s,t)
        bundle['threshold']=t
        scored[name]={'validation':vm,'threshold':t}
        if bundle['kind']=='late':scored[name]['weights']=bundle['weights']
    full_candidates=[n for n in scored if n.startswith('early_fusion') or n=='late_fusion']
    winner=max(full_candidates,key=lambda n:(scored[n]['validation']['recall'],scored[n]['validation']['average_precision']))
    # Freeze candidate choice and thresholds before test metrics.
    for name,bundle in candidates.items():
        s=raw_score(bundle,test);t=bundle['threshold']
        scored[name]['test']=metrics(yt,s,t)
        no_image=test.has_image==0
        known=test.customer_confirmed_valid_rate>.72
        sparse=test.customer_orders_90d<3
        def false_flag(mask):
            use=np.asarray(mask)&(np.asarray(yt)==0)
            return {'valid_claims':int(use.sum()),'flagged':int((s[use]>=t).sum()),
                    'rate':float((s[use]>=t).mean()) if use.any() else None}
        scored[name]['test_subgroup_false_flags']={'no_image':false_flag(no_image),'high_confirmed_valid_rate':false_flag(known),'sparse_customer_history':false_flag(sparse)}
    selected=candidates[winner];joblib.dump(selected,a.out/'risk_model.joblib')
    predictions=test[['claim_id','target','split']].copy()
    predictions['review_score']=raw_score(selected,test)
    predictions['review_flag']=(predictions.review_score>=selected['threshold']).astype(int)
    predictions.to_csv(a.out/'test_risk_scores.csv',index=False)
    report={'synthetic_only':True,'split_counts':{k:{'claims':int(len(v)),'simulated_fraud_claims':int(v.target.sum())} for k,v in [('train',train),('val',val),('test',test)]},
            'selected_model':winner,'selection_rule':'Among full-modality fusion models, maximum validation fraud recall with <=5% valid-claim false flags, tie-break validation average precision.',
            'best_unrestricted_validation_model':max(scored,key=lambda n:(scored[n]['validation']['recall'],scored[n]['validation']['average_precision'])),'models':scored,'warning':'Synthetic behavioural relationships and resampled image scores. Metrics do not establish effectiveness on customers or real refunds.'}
    (a.out/'risk_metrics.json').write_text(json.dumps(report,indent=2))
    print('selected',winner);print(json.dumps(scored[winner],indent=2))
if __name__=='__main__':main()
