"""Research claim scoring. All behavioural model labels are simulated."""
from pathlib import Path
import os
import struct
import tempfile
import threading
import numpy as np
import pandas as pd
import joblib

_NUM_FMT = {'i': ('>b', 1), 'U': ('>B', 1), 'I': ('>h', 2), 'l': ('>i', 4), 'L': ('>q', 8)}
_TYPED_SIZE = {'i': 1, 'U': 1, 'I': 2, 'l': 4, 'L': 8, 'd': 4, 'D': 8}
_LOAD_LOCK = threading.Lock()
_BUNDLE_CACHE = {}


def _extract_ubjson_model(buf):
    """Extract the top-level 'Model' UBJSON section from an XGBoost serialize buffer."""
    def read_num(i):
        fmt, sz = _NUM_FMT[chr(buf[i])]
        return struct.unpack(fmt, buf[i + 1:i + 1 + sz])[0], i + 1 + sz

    def skip_str(i):
        n, i = read_num(i)
        return buf[i:i + n].decode('utf-8'), i + n

    def skip(i):
        t = chr(buf[i]); i += 1
        if t == '{':
            while chr(buf[i]) != '}':
                _, i = skip_str(i)
                i = skip(i)
            return i + 1
        if t == '[':
            if chr(buf[i]) == '#':
                i += 1
                n, i = read_num(i)
                for _ in range(n):
                    i = skip(i)
                return i
            if chr(buf[i]) == '$':
                et = chr(buf[i + 1])
                n, i = read_num(i + 3)
                return i + n * _TYPED_SIZE[et]
            while chr(buf[i]) != ']':
                i = skip(i)
            return i + 1
        if t == 'S':
            _, i = skip_str(i)
            return i
        if t in 'ZTF':
            return i
        return i + _TYPED_SIZE.get(t, 1)

    i = 1
    while chr(buf[i]) != '}':
        key, i = skip_str(i)
        start = i
        i = skip(i)
        if key == 'Model':
            return buf[start:i]
    raise ValueError('UBJSON buffer has no Model section')


def load_bundle(model_path):
    """Load and cache a joblib risk bundle, handling Linux->Windows XGBoost rng_state errors."""
    path = Path(model_path)
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    with _LOAD_LOCK:
        cached = _BUNDLE_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            bundle = joblib.load(path)
        except Exception as exc:
            if 'input stream corrupted' not in str(exc):
                raise
            import xgboost.core as xc
            orig_setstate = xc.Booster.__setstate__

            def compat_setstate(self, state):
                try:
                    orig_setstate(self, state)
                except xc.XGBoostError as err:
                    if 'input stream corrupted' not in str(err):
                        raise
                    # Linux-saved generic_param.rng_state fails MSVC std::mt19937 parsing on Windows;
                    # loading the embedded 'Model' UBJSON skips Config while preserving exact weights.
                    model_bytes = _extract_ubjson_model(bytes(state['handle']))
                    fd, tmp = tempfile.mkstemp(suffix='.ubj')
                    try:
                        with os.fdopen(fd, 'wb') as f:
                            f.write(model_bytes)
                        booster = xc.Booster()
                        booster.load_model(tmp)
                        state['handle'] = booster.handle
                        booster.handle = None
                        self.__dict__.update(state)
                    finally:
                        if os.path.exists(tmp):
                            os.remove(tmp)

            xc.Booster.__setstate__ = compat_setstate
            try:
                bundle = joblib.load(path)
            finally:
                xc.Booster.__setstate__ = orig_setstate
        _BUNDLE_CACHE[key] = bundle
        return bundle

def raw_score(bundle,frame):
    if isinstance(frame,dict):frame=pd.DataFrame([frame])
    if bundle['kind']=='late':
        return sum(w*raw_score(part,frame) for w,part in zip(bundle['weights'],bundle['parts']))
    return bundle['model'].predict_proba(frame[bundle['features']])[:,1]

def explain(bundle,features):
    """Exact model contributions for logistic / XGBoost, local score deltas otherwise."""
    frame=pd.DataFrame([features])
    if bundle['kind']=='late':
        details=[]
        for name,w,part in zip(bundle['part_names'],bundle['weights'],bundle['parts']):
            if w<=0:continue
            component=float(raw_score(part,frame)[0])
            details.append({'modality':name,'weight':float(w),'component_score':component,
                            'weighted_score':float(w*component),'top_features':explain(part,features)})
        return details
    names=bundle['features'];model=bundle['model']
    if bundle['kind']=='logistic':
        transformed=model.named_steps['standardscaler'].transform(frame[names])[0]
        lr=model.named_steps['logisticregression'];vals=transformed*lr.coef_[0]
        kind='log_odds_contribution'
    elif bundle['kind']=='xgboost':
        import xgboost as xgb
        vals=model.get_booster().predict(xgb.DMatrix(frame[names],feature_names=names),pred_contribs=True)[0][:-1]
        kind='log_odds_contribution'
    else:
        actual=float(raw_score(bundle,frame)[0]);vs=[]
        for n in names:
            altered=frame.copy();altered[n]=bundle['medians'][n]
            vs.append(actual-float(raw_score(bundle,altered)[0]))
        vals=np.array(vs);kind='one_feature_local_score_delta'
    ranked=sorted(zip(names,vals),key=lambda kv:abs(kv[1]),reverse=True)[:6]
    return [{'feature':n,'value':float(features[n]),kind:float(v)} for n,v in ranked]

def score_claim(model_path,features):
    bundle=load_bundle(model_path)
    score=float(raw_score(bundle,features)[0])
    return {'review_score':score,'review_threshold':float(bundle['threshold']),
            'priority':'manual_review_priority' if score>=bundle['threshold'] else 'standard_review_queue',
            'model':bundle['name'],'explanation':explain(bundle,features),
            'warning':'Research prototype trained on simulated histories. Score is uncalibrated; every refund remains subject to review.'}
