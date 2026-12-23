"""Summarize the downloaded images and common acquisition confounders."""
import argparse,csv,json,collections
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/fraudbench'))
    p.add_argument('--out',type=Path,default=Path('outputs/fraudbench'))
    args=p.parse_args()
    with (args.root/'manifest.csv').open(encoding='utf-8') as f: rows=list(csv.DictReader(f))
    def summary(group):
        widths=np.array([int(r['width']) for r in group])
        heights=np.array([int(r['height']) for r in group])
        return {'images':len(group),'unique_review_groups':len({r['group'] for r in group}),
                'width_range':[int(widths.min()),int(widths.max())],
                'height_range':[int(heights.min()),int(heights.max())],
                'median_width':float(np.median(widths)),'median_height':float(np.median(heights)),
                'square_fraction':float((widths==heights).mean()),
                'file_extensions':dict(collections.Counter(Path(r['file']).suffix for r in group))}
    report={'dataset':'TristanYan/FraudBench','revision':'27d94c1a4c4b087845f8a8e916473cdd6a5c6011',
            'total':len(rows),'unique_pixel_digests':len({r['pixel_sha256'] for r in rows}),
            'conditions':{k:summary([r for r in rows if r['condition']==k]) for k in sorted({r['condition'] for r in rows})},
            'generators':{k:summary([r for r in rows if r['generator']==k]) for k in sorted({r['generator'] for r in rows})}}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'data_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
