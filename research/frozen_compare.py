"""Validation-only comparison. Last partition is a conservative release gate."""
from research.frozen_scores import *
import numpy as np, json
from sklearn.linear_model import LogisticRegression
from scipy.special import expit,logit
from sklearn.feature_extraction.text import CountVectorizer

def measures(y,z):
    tp=int((z&(y==1)).sum()); fp=int((z&(y==0)).sum())
    fn=int(y.sum())-tp; tn=len(y)-tp-fp-fn
    p=tp/max(tp+fp,1); r=tp/max(tp+fn,1)
    f=2*tp/max(2*tp+fp+fn,1)
    macro=(f+2*tn/max(2*tn+fp+fn,1))/2
    return dict(n=len(y),accuracy=(tp+tn)/len(y),precision=p,recall=r,f1=f,macro=macro,FP=fp,FN=fn,utility=.5*macro+.25*p+.25*r)

def choose(y,s):
    # Evaluate every distinct cutoff, including tied scores as a unit.
    ix=np.argsort(-s)
    end=np.flatnonzero(np.r_[np.diff(s[ix])!=0,True])
    tp=np.cumsum(y[ix])[end]; fp=end+1-tp; fn=y.sum()-tp; tn=len(y)-tp-fp-fn
    p=tp/(tp+fp); r=tp/y.sum()
    m=tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)
    j=np.argmax(.5*m+.25*(p+r))
    return float(s[ix[end[j]]])

def split_masks(d):
    keys=sample().key
    assert list(keys.map(lambda k:hashlib.sha256(k.encode()).hexdigest()))==list(d.key_hash)
    x=CountVectorizer(analyzer='char',ngram_range=(3,3),binary=True).fit_transform(keys)
    a=(x@x.T).tocoo()
    n=x.getnnz(axis=1)
    bad=a.row[(a.row>a.col)&(a.data>=.65*(n[a.row]+n[a.col]-a.data))]
    keep=np.ones(len(d),bool); keep[bad]=False
    return [keep&(np.arange(len(d))//800==i) for i in range(3)]

def features(raw):
    x=raw.copy()
    x[:,[0,2]]=logit(np.clip(raw[:,[0,2]],1e-6,1-1e-6))
    return x

if __name__=='__main__':
    d=pd.read_csv(OUT/'scores.csv')
    fit,tune,gate=split_masks(d)
    y=d.label.to_numpy()
    raw=d[['current'+n for n in NAMES]].to_numpy()
    assert np.isfinite(raw).all()
    old=json.loads((ROOT/'retraining/challenge/validation_thresholds.json').read_text())['thresholds']
    x=features(raw)
    params=[]
    for j in range(3):
        c=LogisticRegression(C=1.0).fit(x[fit,j:j+1],y[fit])
        params.append([float(c.coef_[0,0]),float(c.intercept_[0])])
    a,b=np.array(params).T
    probs=expit(x*a+b)
    def optimize(w):
        s=probs@w
        t=choose(y[tune],s[tune])
        return measures(y[tune],s[tune]>=t)['utility'],list(w),t
    candidates={n:optimize(w) for n,w in zip(NAMES,np.eye(3))}
    candidates['blend']=max(optimize(np.array([i,j,10-i-j])/10) for i in range(1,9) for j in range(1,10-i))
    rows=[]
    for part,mask in [('tune',tune),('gate',gate)]:
        for j,name in enumerate(NAMES):
            rows.append(dict(part=part,model=name+' baseline',**measures(y[mask],raw[mask,j]>=old[name])))
        for name,(_,w,t) in candidates.items():
            rows.append(dict(part=part,model=name,**measures(y[mask],(probs[mask]@w)>=t)))
    report=pd.DataFrame(rows)
    report.to_csv(OUT/'comparison.csv',index=False)
    print(report.round(4).to_string(index=False))
    print(d.filter(like='_changed').sum())
    print(candidates,params)
    info=dict(names=NAMES,calibration=params,options=candidates,counts=[int(i.sum()) for i in (fit,tune,gate)])
    (OUT/'calibration.json').write_text(json.dumps(info,indent=2))
    if (OUT/'stress.csv').exists():
        stress=pd.read_csv(OUT/'stress.csv')
        stress=stress[tune[stress['index']]]
        records=[]
        for mode,g in stress.groupby('mode'):
            for col in ['raw','current','candidate']:
                records.append(dict(mode=mode,variant=col,**measures(y[g['index']],g[col].to_numpy()>=old['MARBERTv2'])))
        df=pd.DataFrame(records)
        df.to_csv(OUT/'ablation.csv',index=False)
        print(df[['mode','variant','n','macro','FP','FN']].round(3))
