"""Food image provenance experiment. No refund decisions."""
from pathlib import Path
import argparse, hashlib, json, csv
import numpy as np
import torch
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
import joblib

def read(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')

def audit(root):
    rows, seen, issues = [], {}, []
    for label in ['real','ai']:
        for path in sorted((root/label).rglob('*')):
            if path.suffix.lower() not in ('.png','.jpg','.jpeg','.webp','.bmp'):
                continue
            try:
                im=read(path)
            except (OSError, ValueError, Image.DecompressionBombError):
                issues.append(f'Unreadable {path}')
                continue
            key=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
            if key in seen:
                if seen[key]!=label:
                    raise ValueError(f'Conflicting labels for {path}')
                issues.append(f'Duplicate {path}')
                continue
            seen[key]=label
            rows.append(dict(path=path.relative_to(root).as_posix(),label=label,
                             width=im.width,height=im.height,digest=key))
    return rows,issues

def main(root,out):
    rows,issues=audit(root)
    y=np.array([int(r['label']=='ai') for r in rows])
    if min(sum(y==i) for i in (0,1))<5:
        raise ValueError('Need at least five unique images under each of real/ and ai/')
    train,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
    out.mkdir(exist_ok=False,parents=True)
    set_train=set(train)
    for i,r in enumerate(rows):
        r['split']='train' if i in set_train else 'test'
    with (out/'manifest.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    weights=ResNet18_Weights.IMAGENET1K_V1
    model=resnet18(weights=weights)
    model.fc=torch.nn.Identity()
    model.to(device).eval()
    transform=weights.transforms()
    features=[]
    with torch.inference_mode():
        for start in range(0,len(rows),16):
            batch=torch.stack([transform(read(root/r['path'])) for r in rows[start:start+16]])
            features.append(model(batch.to(device)).cpu().numpy())
    x=np.concatenate(features)
    head=LogisticRegression(max_iter=1000).fit(x[train],y[train])
    scores=head.predict_proba(x[test])[:,1]
    report=dict(device=device,real=int(sum(y==0)),ai=int(sum(y==1)),skipped=issues,
                train=len(train),test=len(test),auc=roc_auc_score(y[test],scores),
                confusion_real_ai=confusion_matrix(y[test],scores>=.5).tolist(),
                warning='Exploratory random split. No generator or source holdout. Never use for refund decisions.')
    joblib.dump(head,out/'head.joblib')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(report)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    main(args.root,args.out)
