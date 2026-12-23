"""Validation-calibrated image matching evaluation on review-disjoint genuine photos."""
import argparse,csv,io,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageEnhance
from claimguard.fingerprints import fingerprint,fingerprint_bytes,distance

def standard_variations(path,split):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
    im.thumbnail((640,640) if split=='val' else (480,480))
    def encode(img,fmt='JPEG'):
        b=io.BytesIO();img.save(b,format=fmt,quality=82 if split=='val' else 72);return b.getvalue()
    w,h=im.size
    # The crop test differs from stored central crop signatures and differs by split.
    box=(int(w*.04),int(h*.07),int(w*.91),int(h*.95)) if split=='val' else (int(w*.07),int(h*.03),int(w*.94),int(h*.89))
    return {'exact':path.read_bytes(),'jpeg_resize':encode(im),'rotated':encode(im.transpose(Image.Transpose.ROTATE_90)),
            'cropped':encode(im.crop(box)),
            'brightness_adjusted':encode(ImageEnhance.Brightness(im).enhance(1.06 if split=='val' else .94))}

def dataset_rows(split,root):
    with split.open() as f:return [r for r in csv.DictReader(f) if r['label']=='0' and r['split'] in ('val','test')]

def collect(rows,root):
    data={}
    groups=sorted(set(r['group'] for r in rows))
    gallery=[]
    for g in groups:
        # One original per review. Avoid comparing semantically linked photos as negatives.
        r=next(r for r in rows if r['group']==g)
        p=root/r['file'];gallery.append((g,fingerprint(p),p))
    for g,orig,p in gallery:
        for kind,blob in standard_variations(p,rows[0]['split']).items():
            probe=fingerprint_bytes(blob)
            data[(g,kind)]={'same':distance(probe,orig),'unrelated':[distance(probe,x) for h,x,_ in gallery if h!=g]}
    return gallery,data

def summarize(data,t):
    scores=[v['same'] for v in data.values()]
    neg=[d for v in data.values() for d in v['unrelated']]
    kinds={}
    for k in sorted({k[1] for k in data}):
        s=[v['same'] for key,v in data.items() if key[1]==k]
        kinds[k]={'matched':sum(x<=t for x in s),'total':len(s),'recall':float(np.mean(np.asarray(s)<=t))}
    return {'threshold':t,'positive_pairs':len(scores),'matched_pairs':sum(x<=t for x in scores),
            'recall':float(np.mean(np.asarray(scores)<=t)),'negative_pairs':len(neg),
            'false_matches':sum(x<=t for x in neg),'false_match_rate':float(np.mean(np.asarray(neg)<=t)),
            'by_variation':kinds}

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('data/fraudbench'))
    p.add_argument('--split',type=Path,default=Path('outputs/fraudbench/split.csv'))
    p.add_argument('--out',type=Path,default=Path('outputs/phase4/duplicate_report.json'))
    a=p.parse_args();rows=dataset_rows(a.split,a.root)
    val_gallery,val=collect([r for r in rows if r['split']=='val'],a.root)
    test_gallery,test=collect([r for r in rows if r['split']=='test'],a.root)
    candidates=[summarize(val,t) for t in range(0,13)]
    eligible=[r for r in candidates if r['false_match_rate']<=.01]
    best=max(eligible,key=lambda r:(r['recall'],-r['false_match_rate'],-r['threshold']))
    result={'method':'SHA256 raw and decoded pixels; rotation/crop-aware pHash and dHash',
            'validation_review_groups':len(val_gallery),'test_review_groups':len(test_gallery),
            'selection':'Maximize validation recall with <=1% false match per unrelated pair; prefer fewer false matches on ties.',
            'validation':best,'test':summarize(test,best['threshold']),
            'warning':'Test uses transformations of genuine benchmark photographs. Unrelated pairs are not independent. Similarity is not fraud proof.'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
