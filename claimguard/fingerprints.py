"""Defensive duplicate-evidence matching. A match only justifies human review."""
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from scipy.fft import dctn

def _hash_bits(bits):
    return int(''.join('1' if b else '0' for b in bits.ravel()),2)

def _pair(im):
    gray=im.convert('L')
    a=np.asarray(gray.resize((32,32),Image.Resampling.LANCZOS),dtype=float)
    d=dctn(a,norm='ortho')[:8,:8].ravel()
    b=d>np.median(d[1:]);b[0]=False
    dd=np.asarray(gray.resize((9,8),Image.Resampling.LANCZOS),dtype=np.int16)
    return [_hash_bits(b),_hash_bits(dd[:,1:]>dd[:,:-1])]

def fingerprint_bytes(blob):
    if len(blob)>35_000_000:raise ValueError('Image too large')
    with Image.open(io.BytesIO(blob)) as raw:
        if raw.width*raw.height>25_000_000:raise ValueError('Pixel limit exceeded')
        im=ImageOps.exif_transpose(raw).convert('RGB')
    pixel=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
    signatures=[]
    # Same transform set for every image, to support ordinary crop and rotation similarity.
    for angle in (0,90,180,270):
        v=im.rotate(angle,expand=True) if angle else im
        signatures.append(_pair(v))
        w,h=v.size;dx=int(w*.08);dy=int(h*.08)
        signatures.append(_pair(v.crop((dx,dy,w-dx,h-dy))))
    return {'sha256':hashlib.sha256(blob).hexdigest(),'pixel_sha256':pixel,'signatures':signatures}

def fingerprint(path):return fingerprint_bytes(Path(path).read_bytes())

def distance(a,b):
    if a['sha256']==b['sha256'] or a['pixel_sha256']==b['pixel_sha256']:
        return 0
    # Equal weighting of pHash (low-frequency shape) and dHash (local gradients).
    d=min(((p^q).bit_count()+(r^s).bit_count())/2
          for p,r in a['signatures'] for q,s in b['signatures'])
    return int(np.ceil(d))

def lookup(c,fp,at,order_id,threshold):
    # Only earlier, real uploaded prototype evidence; simulated duplicate signals are separate.
    matches=[]
    for r in c.execute("""SELECT e.*, q.order_id, o.customer_id 
        FROM image_evidence e JOIN live_claims q ON q.claim_id=e.claim_id
        JOIN orders o ON o.order_id=q.order_id
        WHERE e.created_at<? AND q.order_id!=?""",(at,order_id)):
        other={'sha256':r['sha256'],'pixel_sha256':r['pixel_sha256'],
               'signatures':json.loads(r['signatures_json'])}
        d=distance(fp,other)
        if d<=threshold:matches.append({'evidence_id':r['evidence_id'],'claim_id':r['claim_id'],
                                      'order_id':r['order_id'],'distance':d,
                                      'same_bytes':fp['sha256']==other['sha256'],
                                      'same_pixels':fp['pixel_sha256']==other['pixel_sha256']})
    return sorted(matches,key=lambda m:(m['distance'],m['claim_id']))

def store_fingerprint(c,evidence_id,claim_id,fp,at):
    c.execute('INSERT INTO image_evidence VALUES (?,?,?,?,?,?)',(evidence_id,claim_id,fp['sha256'],fp['pixel_sha256'],json.dumps(fp['signatures']),at))
