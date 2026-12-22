"""Frozen validation scores. No test or challenge inputs."""
from pathlib import Path
import os, time, re, hashlib
import pandas as pd
from kindify_extras import normalize as app_normalize,check_input
from functools import partial
normalize=partial(app_normalize,robust=False)

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'retraining/data/current_revision_experiment_0750d0d24c0b6a3fe9542a41e0ade38b3fb4d370'
OUT=ROOT/'reports/frozen'
NAMES=['LR','SVM','MARBERTv2']

def variants(t):
    a=normalize(t)
    spaced=re.sub(r'(?<!\w)(?:[ء-ي][\s.*_·/ـ-]+){2,}[ء-ي](?!\w)',lambda m:re.sub('[^ء-ي]','',m[0]),a)
    return dict(current=a,raw=t,spacing=spaced,orthography=spaced.translate(str.maketrans('کی','كي')),
                repeats=re.sub(r'([ء-ي])\1{2,}',r'\1\1',t))

def sample():
    d=pd.read_parquet(DATA/'validation.parquet')
    d=d[d.key.str.len().gt(0)&~d.key.duplicated(False)]
    d=d.sample(frac=1,random_state=93271)
    d=d.iloc[:4000]
    d=d[d.text.map(lambda x: not re.search('[a-zA-Z]',x) and check_input(x)[0]=='ok' and check_input(normalize(x))[0]=='ok')]
    return d.head(2400).reset_index(drop=True)

if __name__=='__main__':
    import torch
    from kindify_predict import Kindify
    torch.set_num_threads(min(4,os.cpu_count()))
    OUT.mkdir(exist_ok=True,parents=True)
    d=sample()
    assert len(d)==2400
    k=Kindify()
    assert k.ft_dir.name=='marbert_S4'
    rows=[variants(t) for t in d.text]
    items=list(dict.fromkeys(t for col in rows[0] for row in rows for t in [row[col]]))
    items.sort(key=len)
    scores={}
    start=time.time()
    for i in range(0,len(items),32):
        batch=items[i:i+32]
        for t,r in zip(batch,k.predict(batch)):
            scores[t]=[r[n]['score'] for n in NAMES]
        if i%256==0: print(len(scores),len(items),round(time.time()-start,1),flush=True)
    out=pd.DataFrame(dict(key_hash=d.key.map(lambda k:hashlib.sha256(k.encode()).hexdigest()),label=d.label))
    for col in rows[0]:
        out[col+'_changed']=[r[col]!=r['current'] for r in rows]
        for j,n in enumerate(NAMES): out[col+n]=[scores[r[col]][j] for r in rows]
    out.to_csv(OUT/'scores.csv',index=False)
    print('done',time.time()-start)
