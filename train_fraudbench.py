"""Train a frozen ResNet-18 feature baseline on the grouped FraudBench split."""
import argparse,csv,json,io
from pathlib import Path
from collections import Counter
import joblib
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, roc_auc_score,
                             confusion_matrix, precision_score, recall_score, f1_score)

def evaluate(y,score,threshold):
    pred=score>=threshold
    cm=confusion_matrix(y,pred,labels=[0,1])
    tn,fp,fn,tp=cm.ravel()
    return dict(n=len(y),accuracy=float(accuracy_score(y,pred)),precision=float(precision_score(y,pred,zero_division=0)),
                recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)),
                auc=float(roc_auc_score(y,score)) if len(set(y))==2 else None,
                average_precision=float(average_precision_score(y,score)) if len(set(y))==2 else None,
                false_positive_rate=float(fp/(fp+tn)) if fp+tn else None,
                confusion_real_ai=cm.tolist())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/fraudbench'))
    p.add_argument('--out',type=Path,default=Path('outputs/fraudbench'))
    args=p.parse_args()
    with (args.out/'split.csv').open(encoding='utf-8') as f:rows=[r for r in csv.DictReader(f) if r['split']!='excluded_holdout']
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    weights=ResNet18_Weights.IMAGENET1K_V1; transform=weights.transforms()
    model=resnet18(weights=weights);model.fc=torch.nn.Identity();model.to(device).eval()
    features=[]
    with torch.inference_mode():
        for start in range(0,len(rows),16):
            batch=[]
            for row in rows[start:start+16]:
                with Image.open(args.root/row['file']) as im:
                    batch.append(transform(ImageOps.exif_transpose(im).convert('RGB')))
            features.append(model(torch.stack(batch).to(device)).cpu().numpy())
            if start%64==0:print(f'Features {min(start+16,len(rows))}/{len(rows)}',flush=True)
    x=np.concatenate(features)
    y=np.array([int(r['label']) for r in rows])
    split=np.array([r['split'] for r in rows]); gen=np.array([r['generator'] for r in rows])
    cond=np.array([r['condition'] for r in rows])
    train=split=='train';val=split=='val';test=split=='test'
    assert all(len(set(y[m]))==2 for m in (train,val,test))
    head=LogisticRegression(max_iter=1500,class_weight='balanced',random_state=42).fit(x[train],y[train])
    score=head.predict_proba(x)[:,1]
    # Choose an operating point from validation only. Scores aren't calibrated fraud probabilities.
    candidates=np.unique(np.r_[0,score[val],np.nextafter(score[val],np.inf),1.0])
    target=.05
    eligible=[t for t in candidates if (score[val & (y==0)]>=t).mean()<=target]
    threshold=float(min(eligible))
    result={'model':'ImageNet ResNet18 (frozen) + class-balanced LogisticRegression',
            'device':device,'counts':dict(Counter(split.tolist())),
            'holdout_generator':'wan2.7-image-pro','threshold_from_validation':threshold,
            'validation_fpr_target':target,'validation':evaluate(y[val],score[val],threshold),
            'test_default_threshold':evaluate(y[test],score[test],.5),
            'test_selected_threshold':evaluate(y[test],score[test],threshold),
            'test_real_damaged_fpr':float((score[test & (cond=='Negative')]>=threshold).mean()) if (test & (cond=='Negative')).any() else None,
            'test_per_generator':{},'warning':'Research only. Image provenance score is not proof of fraud. Dataset-level results, no genuine platform histories.'}
    for g in sorted(set(gen[test])-{'camera'}):
        m=test & ((gen==g)|(y==0))
        result['test_per_generator'][g]=evaluate(y[m],score[m],threshold)
    # Diagnostic: can dimensions alone separate classes? High performance signals
    # potential acquisition confounding rather than reliable forensic evidence.
    dim=np.array([[np.log(float(r['width'])),np.log(float(r['height'])),
                   float(r['width']==r['height'])] for r in rows])
    dim_head=LogisticRegression(class_weight='balanced',max_iter=1000).fit(dim[train],y[train])
    dim_score=dim_head.predict_proba(dim[test])[:,1]
    result['dimension_only_test']=evaluate(y[test],dim_score,.5)
    # Apply identical resize/compression to test images, a proxy for uploads.
    test_rows=[r for r in rows if r['split']=='test']
    compressed_features=[]
    with torch.inference_mode():
        for start in range(0,len(test_rows),16):
            batch=[]
            for row in test_rows[start:start+16]:
                with Image.open(args.root/row['file']) as im:
                    photo=ImageOps.exif_transpose(im).convert('RGB')
                photo.thumbnail((512,512),Image.Resampling.LANCZOS)
                stream=io.BytesIO(); photo.save(stream,format='JPEG',quality=75)
                stream.seek(0)
                with Image.open(stream) as decoded:batch.append(transform(decoded))
            compressed_features.append(model(torch.stack(batch).to(device)).cpu().numpy())
    compressed_score=head.predict_proba(np.concatenate(compressed_features))[:,1]
    result['test_resized_jpeg75']=evaluate(y[test],compressed_score,threshold)
    (args.out/'metrics.json').write_text(json.dumps(result,indent=2))
    joblib.dump(head,args.out/'classifier.joblib')
    with (args.out/'test_scores.csv').open('w',newline='') as f:
        fields=['file','condition','generator','label','score','flag']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i,r in enumerate(rows):
            if test[i]:w.writerow(dict(file=r['file'],condition=r['condition'],generator=r['generator'],label=r['label'],score=score[i],flag=int(score[i]>=threshold)))
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
