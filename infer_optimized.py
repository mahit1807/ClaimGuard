"""Use the optimized ClaimGuard image signal and optional occlusion sensitivity map."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from PIL import Image, ImageDraw
from optimize_fraudbench import standardize, spectral_features, cnn_extractor, SIZE

class ImageSignal:
    def __init__(self,artifacts,threads=4):
        self.spec=json.loads((artifacts/'model_spec.json').read_text())
        if self.spec['size']!=SIZE:raise ValueError('Unexpected input size')
        # Only load a known, trusted model artifact.
        self.head=joblib.load(artifacts/'classifier.joblib')
        self.extractors={}
        import torch
        self.torch=torch
        torch.set_num_threads(threads)
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        for name in self.spec['feature_sources']:
            if name!='frequency':
                self.extractors[name]=cnn_extractor(name,self.device)
    def score(self,images):
        features=[]
        for name in self.spec['feature_sources']:
            if name=='frequency':
                features.append(np.stack([spectral_features(im) for im in images]))
            else:
                model,transform=self.extractors[name]
                chunks=[]
                with self.torch.inference_mode():
                    for i in range(0,len(images),8):
                        batch=self.torch.stack([transform(im) for im in images[i:i+8]]).to(self.device)
                        chunks.append(model(batch).cpu().numpy())
                features.append(np.concatenate(chunks))
        return self.head.predict_proba(np.concatenate(features,axis=1))[:,1]

def occlusion(signal,image,score,output):
    # Perturb normalized pixels with a neutral constant patch.
    # A score change indicates model sensitivity, not an edited region or proof of manipulation.
    n=4;step=SIZE//n;variants=[]
    for y in range(n):
        for x in range(n):
            im=image.copy()
            ImageDraw.Draw(im).rectangle((x*step,y*step,(x+1)*step-1,(y+1)*step-1),fill=(128,128,128))
            variants.append(im)
    diffs=(score-signal.score(variants)).reshape(n,n)
    mag=max(float(np.max(np.abs(diffs))),1e-9)
    rgba=np.zeros((n,n,4),dtype=np.uint8)
    rgba[:,:,:3]=np.where((diffs>=0)[:,:,None],np.array([244,88,51]),np.array([55,120,230]))
    rgba[:,:,3]=np.clip(175*np.abs(diffs)/mag,0,175).astype(np.uint8)
    heat=Image.fromarray(rgba).resize((SIZE,SIZE),Image.Resampling.NEAREST)
    original=image.convert('RGBA')
    result=Image.new('RGB',(SIZE*2,SIZE+65),'white')
    result.paste(original.convert('RGB'),(0,0))
    result.paste(Image.alpha_composite(original,heat).convert('RGB'),(SIZE,0))
    draw=ImageDraw.Draw(result)
    draw.text((8,SIZE+7),'Normalized image',fill='black')
    draw.text((SIZE+8,SIZE+7),'Occlusion sensitivity',fill='black')
    draw.text((8,SIZE+29),'Orange: score decreased. Blue: score increased.',fill='black')
    draw.text((8,SIZE+47),'Sensitivity only; no verified edit locations.',fill='black')
    output.parent.mkdir(exist_ok=True,parents=True)
    result.save(output)
    return diffs.tolist()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--artifacts',type=Path,default=Path('outputs/optimized'))
    p.add_argument('--sensitivity',type=Path)
    a=p.parse_args()
    signal=ImageSignal(a.artifacts)
    im=standardize(a.image,signal.spec['quality'])
    score=float(signal.score([im])[0]);threshold=float(signal.spec['threshold'])
    result={'image_provenance_score':score,'review_threshold':threshold,
            'review_signal':'manual_review' if score>=threshold else 'no_image_flag',
            'note':'Image provenance signal only. No refund approval or denial.'}
    if a.sensitivity:
        result['occlusion_score_changes']=occlusion(signal,im,score,a.sensitivity)
        result['sensitivity_note']='Illustrative score perturbation map; not edit localization.'
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
