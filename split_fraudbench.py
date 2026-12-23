"""Build frozen train/validation/test manifest, keeping related images together."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import random
from PIL import Image, ImageOps
import numpy as np
from scipy.fft import dctn

HOLDOUT_GENERATOR = 'wan2.7-image-pro'
SEED = 42

def phash(path):
    with Image.open(path) as im:
        tiny=ImageOps.exif_transpose(im).convert('L').resize((32,32),Image.Resampling.LANCZOS)
        d=dctn(np.array(tiny,dtype=float),norm='ortho')[:8,:8].ravel()
    bits=d>np.median(d[1:])
    bits[0]=False
    return int(''.join('1' if b else '0' for b in bits),2)

def partition(rows,root):
    parents={r['group']:r['group'] for r in rows}
    def find(x):
        while parents[x]!=x:
            parents[x]=parents[parents[x]]
            x=parents[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parents[max(a,b)]=min(a,b)
    exact=collections.defaultdict(list)
    hashes=[]
    for row in rows:
        exact[row['pixel_sha256']].append(row)
        h=phash(root/row['file'])
        for h2,other_group in hashes:
            if (h^h2).bit_count()<=4:
                union(row['group'],other_group)
        hashes.append((h,row['group']))
    kept=[];conflicts=0;duplicate=0
    for group in exact.values():
        for r in group[1:]:union(group[0]['group'],r['group'])
        if len({r['label'] for r in group})>1:
            conflicts+=len(group)
            continue
        kept.append(group[0])
        duplicate+=len(group)-1
    bycluster=collections.defaultdict(list)
    for r in kept:
        r['cluster']=find(r['group'])
        bycluster[r['cluster']].append(r)
    strata=collections.defaultdict(list)
    for cluster,group in bycluster.items():
        strata[tuple(sorted(set(r['condition'] for r in group)))].append(cluster)
    assignment={}
    rng=random.Random(SEED)
    for keys in sorted(strata):
        groups=sorted(strata[keys]);rng.shuffle(groups)
        # Any singleton stratum goes to train. Larger strata reserve validation/test.
        n=len(groups);n_test=max(1,round(n*.20)) if n>=3 else 0
        n_val=max(1,round(n*.20)) if n>=3 else 0
        for i,g in enumerate(groups):
            assignment[g]='test' if i<n_test else ('val' if i<n_test+n_val else 'train')
    for r in kept:
        split=assignment[r['cluster']]
        if r['generator']==HOLDOUT_GENERATOR and split!='test':
            split='excluded_holdout'
        r['split']=split
    # Check group leakage and holdout exclusion.
    observed=collections.defaultdict(set)
    for r in kept:
        if r['split']!='excluded_holdout':
            observed[r['cluster']].add(r['split'])
        if r['generator']==HOLDOUT_GENERATOR:
            assert r['split'] in ('test','excluded_holdout')
    assert all(len(v)==1 for v in observed.values())
    counts=collections.Counter((r['split'],r['condition'],r['generator']) for r in kept)
    stats={'input':len(rows),'kept':len(kept),'exact_duplicates_dropped':duplicate,
           'conflicting_exact_labels_dropped':conflicts,'review_groups':len(parents),
           'merged_groups':len(bycluster),'seed':SEED,'held_out_generator':HOLDOUT_GENERATOR,
           'counts':[{'split':k[0],'condition':k[1],'generator':k[2],'n':v} for k,v in sorted(counts.items())]}
    return kept,stats

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/fraudbench'))
    p.add_argument('--out',type=Path,default=Path('outputs/fraudbench'))
    a=p.parse_args()
    with (a.root/'manifest.csv').open(encoding='utf-8') as f: rows=list(csv.DictReader(f))
    if len(rows)!=800: raise ValueError(f'Expected 800 verified downloads, found {len(rows)}')
    kept,stats=partition(rows,a.root)
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'split.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(kept[0]))
        w.writeheader();w.writerows(kept)
    (a.out/'split_report.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
