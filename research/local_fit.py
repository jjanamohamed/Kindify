"""CPU experiment. Test labels are used only after model selection and saving."""
from research.local_prepare import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline,FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix
from scipy.special import expit
from itertools import product
import joblib
def metrics(y,z):
    tn,fp,fn,tp=map(int,confusion_matrix(y,z,labels=[0,1]).ravel())
    t=tp/max(1,tp+fn);s=tn/max(1,tn+fp)
    f=2*tp/max(1,2*tp+fp+fn);m=(f+2*tn/max(1,2*tn+fp+fn))/2
    return dict(n=len(y),accuracy=(tp+tn)/len(y),balanced=(s+t)/2,precision=tp/max(1,tp+fp),recall=t,safe=s,f1=f,macro=m,FP=fp,FN=fn,TP=tp,TN=tn)
def model_data():
    d=pd.read_pickle(P/'study.pkl')
    chunks=[]
    for pos in range(0,len(d),128):
        f=np.load(P/f'batch{pos}.npz')
        assert str(f['fingerprint'])==hashlib.sha256(json.dumps(d.clean.iloc[pos:pos+128].tolist()).encode()).hexdigest()
        chunks.append(f)
    emb=np.vstack([f['features'] for f in chunks])
    raw=np.vstack([f['scores'] for f in chunks])
    audit=pd.read_csv(DATA/'pair_train_reviewed.csv')
    veto=set(audit.loc[audit.excluded_from_experiment,'group'])
    excluded=(d.domain.eq('pairs')&d.group.isin(veto)&d.part.eq('train'))
    flagged=set(pd.read_csv(P/'context_key.csv').text)|set(pd.read_csv(P/'conflict_key.csv').text)
    excluded|=d.part.eq('train')&d.text.isin(flagged)
    # Remove entire earlier groups for strong embedding similarities or near key overlap.
    priority=d.part.map(dict(train=0,cal=1,validation=2,test=3)).to_numpy()
    centered=emb-emb[(priority==0)&~excluded].mean(axis=0)
    normalized=centered/np.maximum(np.linalg.norm(centered,axis=1,keepdims=True),1e-8)
    refs=np.load(P/'reference.npy')-emb[(priority==0)&~excluded].mean(axis=0)
    refs/=np.maximum(np.linalg.norm(refs,axis=1,keepdims=True),1e-8)
    excluded|=(priority==0)&np.any(normalized@refs.T>=.80,axis=1)
    earlier=priority[:,None]<priority[None,:]
    excluded|=np.any((normalized@normalized.T>=.90)&earlier,axis=1)
    from sklearn.feature_extraction.text import CountVectorizer
    keys=d.clean.map(key)
    x=CountVectorizer(analyzer='char',ngram_range=(3,3),binary=True).fit_transform(keys)
    a=(x@x.T).tocoo();n=x.getnnz(axis=1)
    ix=a.row[earlier[a.row,a.col]&(a.data>=.35*(n[a.row]+n[a.col]-a.data))]
    excluded.iloc[ix]=True
    keep=~d.unit.isin(set(d.unit[excluded]))
    d.loc[~keep,['unit','domain','part']].to_csv(P/'excluded.csv',index=False)
    d=d[keep].reset_index(drop=True)
    assert d.groupby(d.clean.map(key)).part.nunique().max()==1
    assert not d.loc[d.part.eq('train'),'text'].isin(flagged).any()
    assert d[d.domain.eq('pairs')].groupby('pair_id').label.sum().eq(1).all()
    assert not set(d.loc[d.part.eq('train')&d.domain.eq('pairs'),'group'])&veto
    return d,emb[keep],raw[keep]
def run():
    d,e,raw=model_data()
    print(d.groupby(['domain','part']).size(),flush=True)
    y=d.label.to_numpy()
    fit,cal,val,test=[d.part.eq(n).to_numpy() for n in ['train','cal','validation','test']]
    domains=['HAYAA','pairs']
    masks=[val&d.domain.eq(n).values for n in domains]
    vec=FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True))])
    x=vec.fit(d.clean[fit]).transform(d.clean)
    lr=LogisticRegression(C=2,class_weight='balanced',max_iter=500,solver='liblinear',random_state=4071)
    svm=LinearSVC(C=.5,class_weight='balanced',random_state=4071,max_iter=5000)
    head=make_pipeline(StandardScaler(),LogisticRegression(C=.01,class_weight='balanced',max_iter=500,solver='liblinear',random_state=4071))
    models=[('localLR',lr,x),('localSVM',svm,x),('embeddingLR',head,e)]
    saved={'tfidf':vec}
    names=['LR','SVM','S4','ensemble']
    th=json.loads((P/'thresholds.json').read_text())
    scores=dict(zip(names,raw.T))
    cuts=dict(zip(names,th))
    def quality(s,t):
        values=[]
        for m in masks:
            a=y[m]; b=s[m]>=t
            tp=np.sum(b&(a==1));tn=np.sum(~b&(a==0))
            err=len(a)-tp-tn
            values.append((tp/a.sum()+tn/(len(a)-a.sum())+2*tp/(2*tp+err)+2*tn/(2*tn+err))/4)
        return float(np.mean(values))
    def optimize(s):
        return max((quality(s,t),float(t)) for t in np.arange(.05,.96,.025))
    for name,model,X in models:
        model.fit(X[fit],y[fit])
        margin=model.decision_function(X).reshape(-1,1)
        sigmoid=LogisticRegression().fit(margin[cal],y[cal])
        scores[name]=sigmoid.predict_proba(margin)[:,1]
        cuts[name]=optimize(scores[name])[1]
        saved[name]=(model,sigmoid)
    order=['ensemble','localLR','localSVM','embeddingLR']
    matrix=np.stack([scores[k] for k in order],axis=1)
    _,t,w=max((*optimize((matrix*np.array(w)/5).sum(axis=1)),w) for w in product(range(6),repeat=4) if sum(w)==5 and 0<w[0]<5)
    scores['mix']=matrix@(np.array(w)/5);cuts['mix']=t
    valid={k:[metrics(y[m],s[m]>=cuts[k]) for m in masks] for k,s in scores.items()}
    passed=[k for k in ['localLR','localSVM','embeddingLR','mix'] if all(a[key]>=b[key] for a,b in zip(valid[k],valid['ensemble']) for key in ['recall','safe','macro']) and quality(scores[k],cuts[k])>quality(scores['ensemble'],cuts['ensemble'])]
    config=dict(order=order,weights=(np.array(w)/5).tolist(),thresholds=cuts,validation=valid,eligible=passed)
    (R/'selection.json').write_text(json.dumps(config,indent=2))
    joblib.dump((saved,config),P/'experimental.joblib')
    records=[]
    for dom in domains+['synthetic']:
        g=d[test&d.domain.eq(dom)]
        for by in ['overall','dialect','category','source']:
            if by=='source' and dom!='HAYAA':continue
            groups=[('all',g)] if by=='overall' else g.groupby(by)
            for group,rows in groups:
                ix=rows.index
                for name,s in scores.items():
                    records.append(dict(domain=dom,by=by,group=group,model=name,**metrics(y[ix],s[ix]>=cuts[name])))
    result=pd.DataFrame(records)
    result.to_csv(R/'metrics.csv',index=False)
    print(result[result.by.eq('overall')].round(3).to_string(index=False))
    print('validation gate',passed)
    d.groupby(['domain','part','label']).size().to_csv(R/'counts.csv')
    d.loc[test,['text','source','domain','dialect','category','label']].assign(**{k:s[test] for k,s in scores.items()}).to_csv(P/'test_scores.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__':run()
