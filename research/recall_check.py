from research.frozen_compare import *
import torch
from kindify_predict import Kindify

def select(x,y,minimum):
    best=None
    for i in range(1,9):
        for j in range(1,10-i):
            w=[i/10,j/10,(10-i-j)/10]
            s=x@w
            for t in np.unique(s[y==1])[:int(y.sum()-minimum)+1]:
                m=measures(y,s>=t)
                if m['FN']>y.sum()-minimum: continue
                row=(m['utility'],w,float(t))
                best=max(best,row) if best else row
    return best

if __name__=='__main__':
    info=json.loads((OUT/'calibration.json').read_text())
    a,b=np.array(info['calibration']).T
    d=pd.read_csv(OUT/'scores.csv')
    _,mask,_=split_masks(d)
    x=d.loc[mask,['current'+n for n in NAMES]].to_numpy()
    y=d.label.to_numpy()[mask]
    thresholds=json.loads((ROOT/'retraining/challenge/validation_thresholds.json').read_text())['thresholds']
    best=select(expit(features(x)*a+b),y,int(y[x[:,2]>=thresholds['MARBERTv2']].sum()))
    print('locked',best,flush=True)
    _,w,t=best
    data=pd.read_parquet(DATA/'validation.parquet')
    data=data[data.key.str.len().gt(0)&~data.key.duplicated(False)].sample(frac=1,random_state=93271).iloc[4000:6000]
    data=data[data.text.map(lambda x:not re.search('[a-zA-Z]',x) and check_input(x)[0]=='ok' and check_input(normalize(x))[0]=='ok')].head(800)
    keys=pd.concat([sample().key,data.key],ignore_index=True)
    v=CountVectorizer(analyzer='char',ngram_range=(3,3),binary=True).fit_transform(keys)
    n=v.getnnz(axis=1)
    z=(v[2400:]@v.T).tocoo()
    bad=z.row[(z.row+2400>z.col)&(z.data>=.65*(n[z.row+2400]+n[z.col]-z.data))]
    data=data.iloc[~np.isin(np.arange(len(data)),bad)]
    torch.set_num_threads(4)
    k=Kindify()
    assert k.ft_dir.name=='marbert_S4'
    data=data.sort_values('text',key=lambda col:col.str.len())
    r=k.predict(data.text.map(normalize).tolist())
    raw=np.array([[row[n]['score'] for n in NAMES] for row in r])
    y=data.label.to_numpy()
    result={name:measures(y,raw[:,i]>=thresholds[name]) for i,name in enumerate(NAMES)}
    result['blend']=measures(y,expit(features(raw)*a+b)@w>=t)
    print(result)
    (OUT/'recall.json').write_text(json.dumps(dict(calibration=info['calibration'],weights=w,threshold=t,validation=result),indent=2))
