from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq
from sklearn.feature_extraction.text import HashingVectorizer
from retraining.prepare_current_revision import dup_key
from research.frozen_scores import DATA
from kindify_extras import normalize
import json,hashlib,re
R=Path('local_study')
P=R/'private'
P.mkdir(exist_ok=True,parents=True)
def key(t): return dup_key(normalize(str(t)))
def contrast():
    frame=pd.read_csv(R/'contrast.tsv',sep='\t')
    return pd.concat([frame[['dialect','category']].assign(text=frame[c],label=y,group=frame.index) for c,y in [('attack',1),('counterpart',0)]],ignore_index=True)
def scan(ref,files):
    hv=HashingVectorizer(analyzer='char',ngram_range=(3,3),binary=True,alternate_sign=False,norm=None,n_features=2**21,dtype=np.float32)
    keys=list(map(key,ref))
    a=hv.transform(keys); n=a.getnnz(axis=1)
    mx=np.zeros(len(keys)); exact=set()
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=4000,columns=['text']):
            texts=b.column(0).to_pylist()
            ks=[dup_key(t) for t in texts]
            exact.update(set(keys).intersection(ks))
            x=hv.transform(ks)
            m=(x@a.T).tocoo()
            sim=m.data/(x.getnnz(axis=1)[m.row]+n[m.col]-m.data)
            np.maximum.at(mx,m.col,sim)
        print(f.name,'scanned',flush=True)
    return np.array([k in exact for k in keys]),mx
if __name__=='__main__':
    src=next(Path('retraining/data').glob('hayaa_source_075*'))
    c=contrast()
    exact,similarity=scan(c.text,list(src.glob('*.parquet')))
    c['exact']=exact;c['max_jaccard']=similarity
    c.to_csv(R/'overlap.csv',index=False,encoding='utf-8-sig')
    print('exact',exact.sum(),'near',sum(similarity>=.55))
