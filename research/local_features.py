from research.local_prepare import *
import os
os.environ['HF_HUB_OFFLINE']='1'
from kindify_predict import Kindify,prep
from kindify_ensemble import combine,NAMES
from scipy import sparse
import torch,time
torch.set_num_threads(4)
def choose_data():
    pairs=pd.read_csv('retraining/data/pairs_all.csv')
    assert pairs.groupby('group').split.nunique().max()==1
    reviewed=pd.read_csv(DATA/'pair_train_reviewed.csv')
    valid_groups=set(reviewed.group)-set(pairs[~pairs.pair_id.isin(reviewed.pair_id)].group)
    pairs=pairs[(pairs.split!='train')|pairs.group.isin(valid_groups)].copy()
    pairs=pairs[~pairs.group.isin(pairs.loc[pairs.pair_id.isin([180,356,394]),'group'])]
    pairs['source']='pairs'
    new=contrast().assign(split='test',source='synthetic')
    frames=[pairs,new]
    reserved=set((R/'reserved_hashes.txt').read_text().splitlines())
    for split,size in [('train',1800),('validation',750),('test',500)]:
        f=pd.read_parquet(DATA/(split+'.parquet'),columns=['text','label','key','origin','source'])
        blind=set(t for t in f.text if hashlib.sha256(t.encode()).hexdigest() in reserved) if split=='test' else set()
        f=f[(f.origin=='HAYAA_current_revision')&~f.text.isin(blind)&f.key.str.len().ge(6)&~f.key.duplicated(False)]
        f=f.sample(frac=1,random_state=4071).head(size*2)
        f=f[~f.text.str.contains('[a-zA-Z]')].head(size).copy()
        f['group']=np.arange(len(f))+10000
        f['split']=split
        frames.append(f)
    d=pd.concat(frames,ignore_index=True)
    d['domain']=np.where(d.source.isin(['pairs','synthetic']),d.source,'HAYAA')
    d['unit']=d.domain+d.split+d.group.astype(str)
    d['clean']=d.text.map(normalize)
    stress=Path('reports/diagnostic_inputs.txt').read_text('utf8').splitlines()
    for p,col in [('retraining/suite_results_before.csv','input'),('retraining/challenge/development_40.csv','text'),('retraining/challenge/heldout_200.csv','text')]:
        stress+=pd.read_csv(p)[col].dropna().tolist()
    for p in Path('retraining').glob('suite_results_demo_layer.csv'):
        stress.extend(pd.read_csv(p).sent.dropna().tolist())
    # Exclude related training groups. Validation takes precedence over train, test over validation.
    keys=[key(t) for t in list(d.text)+stress]
    hv=HashingVectorizer(analyzer='char',ngram_range=(3,3),binary=True,norm=None,n_features=2**21,alternate_sign=False,dtype=np.float32)
    x=hv.transform(keys); n=x.getnnz(axis=1)
    z=(x[:len(d)]@x.T).tocoo()
    priority=np.r_[d.split.map(dict(train=0,validation=1,test=2)).values,np.full(len(stress),1)]
    bad=(priority[z.row]<priority[z.col])&(z.data>=.35*(n[z.row]+n[z.col]-z.data))
    remove=set(d.unit.iloc[z.row[bad]])
    levels={}
    for k,l in zip(keys,priority):levels[k]=max(l,levels.get(k,-1))
    remove.update(u for u,k,l in zip(d.unit,keys,priority) if not k or levels[k]>l)
    # Guard the small HAYAA training sample against the full prepared evaluation partitions.
    h=d[(d.domain=='HAYAA')&(d.split=='train')&~d.unit.isin(remove)]
    hit,sim=scan(h.text,[DATA/'validation.parquet',DATA/'test.parquet'])
    remove.update(h.unit[hit|(sim>=.55)])
    print('units removed',len(remove),flush=True)
    d=d[~d.unit.isin(remove)].copy()
    d['part']=d.split
    for domain,g in d[d.split=='validation'].groupby('domain'):
        ids=g.unit.drop_duplicates().sample(frac=1,random_state=4071)
        d.loc[d.unit.isin(ids.iloc[:len(ids)//2]),'part']='cal'
    assert d.groupby('unit').part.nunique().max()==1
    print(d.groupby(['domain','part','label']).size(),flush=True)
    return d.sort_values('clean',key=lambda v:v.str.len()).reset_index(drop=True)
if __name__=='__main__':
    d=choose_data()
    d.to_pickle(P/'study.pkl')
    k=Kindify()
    assert k.ft_dir.name=='marbert_S4'
    start=time.time()
    for pos in range(0,len(d),128):
        path=P/f'batch{pos}.npz'
        rows=d.iloc[pos:pos+128]
        fingerprint=hashlib.sha256(json.dumps(rows.clean.tolist()).encode()).hexdigest()
        if path.exists() and str(np.load(path)['fingerprint'])==fingerprint:continue
        ts=[prep(t,**k.b['prep']) for t in rows.clean]
        emb=k._embed(ts)
        scores=np.zeros((len(ts),4))
        if not rows.part.eq('train').all():
            original=k._embed
            try:
                k._embed=lambda t:emb
                pred=k.predict(rows.clean.tolist())
            finally:k._embed=original
            for i,r in enumerate(pred):
                scores[i]=[r[n]['score'] for n in NAMES]+[combine(r,k.ft_dir.name)['score']]
        np.savez(path,features=emb,scores=scores,fingerprint=fingerprint)
        print(pos,len(d),round(time.time()-start,1),flush=True)
    (P/'thresholds.json').write_text(json.dumps([k.thresholds['LR'],k.thresholds['SVM'],k.ft_threshold,__import__('kindify_ensemble').CONFIG['threshold']]))
