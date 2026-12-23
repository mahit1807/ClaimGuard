"""Research-only image provenance model comparison on the fixed FraudBench split.

No original width, height, metadata, customer profile, or refund decision is a model input.
Choose model and threshold on validation only. Report the previously explored test split
for comparison, with an additional class-independent compression stress test.
"""
import argparse
import csv
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter, laplace
from scipy.fft import dctn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (roc_auc_score,average_precision_score,confusion_matrix,
                             accuracy_score,precision_score,recall_score,f1_score)
import joblib

SIZE=320
QUALITIES={'standard':90,'stress':65}
HOLDOUT='wan2.7-image-pro'
SEED=42

def standardize(path,quality=90):
    """Uniform raster size, RGB and JPEG codec for all classes."""
    with Image.open(path) as im:
        image=ImageOps.exif_transpose(im).convert('RGB').resize((SIZE,SIZE),Image.Resampling.LANCZOS)
    buf=io.BytesIO()
    image.save(buf,format='JPEG',quality=quality,subsampling=2)
    buf.seek(0)
    with Image.open(buf) as out:return out.copy()

def prepare_one(task):
    path,cache,name=task
    for view,q in QUALITIES.items():
        outfile=cache/view/(name+'.png')
        if not outfile.exists():
            image=standardize(path,q)
            tmp=outfile.with_suffix('.tmp')
            image.save(tmp,format='PNG')
            tmp.replace(outfile)
    return name

def build_cache(rows,root,cache,workers):
    for view in QUALITIES:(cache/view).mkdir(parents=True,exist_ok=True)
    jobs=[(root/r['file'],cache,Path(r['file']).stem) for r in rows]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,_ in enumerate(pool.map(prepare_one,jobs),1):
            if i%100==0 or i==len(jobs):print(f'Normalized {i}/{len(jobs)} images',flush=True)

def spectral_features(im):
    """Texture/gradient/residual & frequency statistics, pooled over local tiles.

    These are handcrafted forensic candidates, not pixel-level manipulation labels.
    """
    y=np.asarray(im.convert('YCbCr'),dtype=np.float32)/255.
    g=y[:,:,0]
    smooth=gaussian_filter(g,1)
    resid=g-smooth
    gx=np.diff(g,axis=1);gy=np.diff(g,axis=0)
    zz=laplace(g)
    def stats(z):
        a=np.abs(z).ravel()
        return [float(a.mean()),float(a.std()),*np.quantile(a,[.1,.5,.9,.99]).tolist()]
    features=[]
    for z in (resid,zz,gx,gy,y[:,:,1]-gaussian_filter(y[:,:,1],1),y[:,:,2]-gaussian_filter(y[:,:,2],1)):
        features.extend(stats(z))
    # Frequency bands of 80-pixel tiles. Relative energy avoids exposure magnitude.
    tiles=[]
    h,w=g.shape
    for top in range(0,h,80):
        for left in range(0,w,80):
            tile=g[top:top+80,left:left+80]
            if tile.shape!=(80,80):continue
            window=np.hanning(80)
            f=np.abs(np.fft.rfft2((tile-tile.mean())*window[:,None]*window[None,:]))**2
            fy=np.fft.fftfreq(80)[:,None];fx=np.fft.rfftfreq(80)[None,:]
            rr=(fx**2+fy**2)**.5
            total=f.sum()+1e-10
            rings=[float(f[(rr>=a)&(rr<b)].sum()/total) for a,b in zip([0,.04,.08,.16,.24,.32,.40,.50],[.04,.08,.16,.24,.32,.40,.50,.72])]
            r=resid[top:top+80,left:left+80]
            l=zz[top:top+80,left:left+80]
            tiles.append(rings+stats(r)+stats(l))
    tiles=np.asarray(tiles)
    features.extend(tiles.mean(axis=0));features.extend(tiles.std(axis=0))
    features.extend(np.quantile(tiles,.1,axis=0));features.extend(np.quantile(tiles,.9,axis=0))
    # Pool absolute block-DCT coefficients after the uniform JPEG operation.
    for channel in range(3):
        z=y[:,:,channel]
        blocks=z.reshape(h//8,8,w//8,8).transpose(0,2,1,3).reshape(-1,8,8)
        d=np.abs(dctn(blocks,axes=(-2,-1),norm='ortho')).reshape(-1,64)[:,1:]
        features.extend(np.log1p(100*d.mean(axis=0)))
        features.extend((d<.002).mean(axis=0))
    return np.asarray(features,dtype=np.float32)

def fft_one(task):
    cache,name,views=task
    out=[]
    for view in views:
        with Image.open(cache/view/(name+'.png')) as im:
            out.append(spectral_features(im))
    return out

def extract_frequency(rows,cache,workers):
    views=list(QUALITIES)
    jobs=[(cache,Path(r['file']).stem,views) for r in rows]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        feats=np.asarray(list(pool.map(fft_one,jobs,chunksize=8)),dtype=np.float32)
    return {v:feats[:,i,:] for i,v in enumerate(views)}

def cnn_extractor(name,device):
    import torch
    from torchvision import models
    if name=='resnet50':
        w=models.ResNet50_Weights.IMAGENET1K_V2
        m=models.resnet50(weights=w);m.fc=torch.nn.Identity()
    elif name=='efficientnet_b0':
        w=models.EfficientNet_B0_Weights.IMAGENET1K_V1
        m=models.efficientnet_b0(weights=w);m.classifier=torch.nn.Identity()
    elif name=='convnext_tiny':
        w=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        m=models.convnext_tiny(weights=w);m.classifier[2]=torch.nn.Identity()
    else:raise ValueError(name)
    return m.to(device).eval(),w.transforms()

def extract_cnn(name,rows,cache,device,batchsize):
    import torch
    model,transform=cnn_extractor(name,device)
    features={}
    for view in QUALITIES:
        chunks=[]
        with torch.inference_mode():
            for start in range(0,len(rows),batchsize):
                batch=[]
                for row in rows[start:start+batchsize]:
                    with Image.open(cache/view/(Path(row['file']).stem+'.png')) as im:
                        batch.append(transform(im.convert('RGB')))
                chunks.append(model(torch.stack(batch).to(device)).cpu().numpy())
                if start%(batchsize*5)==0:print(f'{name} {view} {min(start+batchsize,len(rows))}/{len(rows)}',flush=True)
        features[view]=np.concatenate(chunks)
    del model
    return features

def metrics(y,score,t):
    pred=score>=t
    cm=confusion_matrix(y,pred,labels=[0,1])
    tn,fp,fn,tp=cm.ravel()
    return {'n':int(len(y)),'auc':float(roc_auc_score(y,score)) if len(set(y))==2 else None,
            'average_precision':float(average_precision_score(y,score)) if len(set(y))==2 else None,
            'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),
            'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),
            'false_positive_rate':float(fp/(tn+fp)) if tn+fp else None,
            'confusion_real_ai':cm.tolist()}

def threshold_at_fpr(y,score,target=.05):
    neg=np.sort(score[y==0])[::-1]
    if not len(neg):raise ValueError('No genuine validation images')
    allowed=int(np.floor(target*len(neg)))
    return float(np.nextafter(neg[min(allowed,len(neg)-1)],np.inf))

def combined_features(names,features):
    # Standardization is fitted on training rows inside the pipeline.
    return {v:np.concatenate([features[n][v] for n in names],axis=1) for v in QUALITIES}

def model_search(feat,y,train,val):
    x_train=np.concatenate([feat[v][train] for v in QUALITIES],axis=0)
    y_train=np.tile(y[train],len(QUALITIES))
    best=None
    for C in (.001,.01,.1,1.0):
        h=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=1500,class_weight='balanced',random_state=SEED))
        h.fit(x_train,y_train)
        vs=h.predict_proba(feat['standard'][val])[:,1]
        stress=h.predict_proba(feat['stress'][val])[:,1]
        # Both validation views must meet the FPR target under the same threshold.
        threshold=max(threshold_at_fpr(y[val],vs),threshold_at_fpr(y[val],stress))
        m=metrics(y[val],vs,threshold);ms=metrics(y[val],stress,threshold)
        key=(min(m['recall'],ms['recall']),(m['auc']+ms['auc'])/2)
        if best is None or key>best[0]:best=(key,h,C,threshold,m,ms)
    return best

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/fraudbench'))
    p.add_argument('--split',type=Path,default=Path('outputs/fraudbench/split.csv'))
    p.add_argument('--out',type=Path,default=Path('outputs/optimized'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batchsize',type=int,default=24)
    p.add_argument('--models',nargs='+',default=['resnet50','efficientnet_b0','convnext_tiny'])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with a.split.open(encoding='utf-8') as f:rows=[r for r in csv.DictReader(f) if r['split']!='excluded_holdout']
    y=np.array([int(r['label']) for r in rows]);split=np.array([r['split'] for r in rows])
    cond=np.array([r['condition'] for r in rows]);gen=np.array([r['generator'] for r in rows])
    train=split=='train';val=split=='val';test=split=='test'
    assert len(rows)==719 and all(len(set(y[k]))==2 for k in (train,val,test))
    assert not np.any((gen==HOLDOUT)&(train|val))
    assert not (set(r['cluster'] for r in rows if r['split']=='train') & set(r['cluster'] for r in rows if r['split']=='test'))
    cache=a.root/'normalized320'
    build_cache(rows,a.root,cache,a.workers)
    features={}
    cache_features=a.root/'optimized_features'
    cache_features.mkdir(exist_ok=True)
    for name in ['frequency',*a.models]:
        path=cache_features/(name+'.npz')
        if path.exists():
            with np.load(path) as data:features[name]={v:data[v] for v in QUALITIES}
        else:
            if name=='frequency':
                print('Extracting handcrafted texture/frequency features',flush=True)
                features[name]=extract_frequency(rows,cache,a.workers)
            else:
                import torch
                torch.set_num_threads(a.threads)
                device='cuda' if torch.cuda.is_available() else 'cpu'
                features[name]=extract_cnn(name,rows,cache,device,a.batchsize)
            np.savez_compressed(path,**features[name])
        print(f'{name}: {features[name]["standard"].shape}',flush=True)
    candidates={name:[name] for name in features}
    for name in a.models:candidates[name+'_frequency']=[name,'frequency']
    if len(a.models)>1:candidates['all_features']=list(features)
    report={'data':dict(Counter(split.tolist())),'normalization':{'size':[SIZE,SIZE],'qualities':QUALITIES},
            'preprocessing':'RGB, resize square, common JPEG encode/decode. No size or metadata feature.',
            'held_out_generator':HOLDOUT,'models':{},'selection':'Maximize worst-view validation recall at <=5% genuine validation false flags, tie-break average validation AUROC. Exploratory reuse of previous test set.',
            'warning':'Research only; scores are not calibrated fraud probabilities. Do not deny refunds from image scores.'}
    fitted={}
    for name,names in candidates.items():
        feat=combined_features(names,features)
        key,head,C,t,m,ms=model_search(feat,y,train,val)
        fitted[name]=(key,head,t,names)
        report['models'][name]={'C':C,'threshold':t,'feature_sources':names,'validation':m,'validation_stress':ms}
        print(f'{name}: validation worst-view recall={key[0]:.3f}, mean AUC={key[1]:.3f}',flush=True)
    winner=max(fitted,key=lambda n:fitted[n][0])
    report['selected_model']=winner
    # Freeze selected candidate before computing any test metrics.
    for name,(key,head,t,names) in fitted.items():
        feat=combined_features(names,features);entry=report['models'][name]
        for v in QUALITIES:
            score=head.predict_proba(feat[v][test])[:,1]
            entry['test_'+v]=metrics(y[test],score,t)
            entry['test_'+v]['damaged_genuine_fpr']=float((score[cond[test]=='Negative']>=t).mean())
            entry['test_'+v]['unseen_generator_recall']=float((score[gen[test]==HOLDOUT]>=t).mean())
            ind=(gen[test]==HOLDOUT)|(y[test]==0)
            entry['test_'+v]['unseen_generator_auc']=float(roc_auc_score(y[test][ind],score[ind]))
        if name==winner:
            joblib.dump(head,a.out/'classifier.joblib')
            spec={'name':name,'feature_sources':names,'threshold':t,'quality':QUALITIES['standard'],'size':SIZE,
                  'warning':report['warning']}
            (a.out/'model_spec.json').write_text(json.dumps(spec,indent=2))
            score=head.predict_proba(feat['standard'][test])[:,1]
            with (a.out/'selected_test_scores.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['file','condition','generator','label','score','flag'])
                for r,sc in zip([r for r in rows if r['split']=='test'],score):
                    w.writerow([r['file'],r['condition'],r['generator'],r['label'],sc,int(sc>=t)])
    (a.out/'metrics.json').write_text(json.dumps(report,indent=2))
    print('Selected:',winner,flush=True)
    print(json.dumps(report['models'][winner],indent=2),flush=True)

if __name__=='__main__':main()
