"""Prepare local blind re-annotation of a reserved HAYAA subset. Never feed it to tuning."""
from research.frozen_scores import *


if __name__=='__main__':
    pool=pd.read_parquet(DATA/'test.parquet',columns=['text','key','source'])
    pool=pool[~pool.key.duplicated(False)&pool.key.str.len().ge(10)]
    pool=pool.sample(frac=1,random_state=71109)
    pool=pool[~pool.text.str.contains(r'[a-zA-Z@]')].head(420).reset_index(drop=True)
    refs=pool.text.tolist()
    # Check all reference candidates, not only the nearest neighbour.
    from sklearn.feature_extraction.text import HashingVectorizer
    import numpy as np
    hv=HashingVectorizer(analyzer='char',ngram_range=(3,3),binary=True,norm=None,alternate_sign=False,n_features=2**20,dtype=np.float32)
    a=hv.transform(refs); count=a.getnnz(axis=1)
    bad=np.zeros(len(pool),bool)
    for split in ('train','validation','self'):
        import pyarrow.parquet as pq
        batches=[refs] if split=='self' else (b.column(0).to_pylist() for b in pq.ParquetFile(DATA/(split+'.parquet')).iter_batches(batch_size=4096,columns=['text']))
        for batch in batches:
            x=hv.transform(batch)
            inter=(x@a.T).toarray()
            mask=inter>=.55*(x.getnnz(axis=1)[:,None]+count-inter)
            if split=='self': np.fill_diagonal(mask,False)
            bad|=mask.any(axis=0)
    selected=pool[~bad].groupby('source',sort=False).head(25).head(200).copy()
    selected['id']=selected.key.map(lambda s:hashlib.sha256(s.encode()).hexdigest()[:16])
    assert len(selected)==200
    dest=OUT/'blind'
    dest.mkdir(exist_ok=True,parents=True)
    selected[['id','source']].to_csv(dest/'source_map.csv',index=False)
    for r in [1,2]:
        path=dest/f'reviewer_{r}.csv'
        if not path.exists():
            selected[['id','text']].sample(frac=1,random_state=r).assign(dialect='',category='',label='',rationale='').to_csv(path,index=False,encoding='utf-8-sig')
    print(len(selected),selected.source.nunique())
