"""Diagnostic only. Supply UTF-8 text in a file, one comment per line."""
import os,sys,json,tempfile
from pathlib import Path
from unittest.mock import patch
os.environ.update(HF_HUB_OFFLINE='1',GRADIO_ANALYTICS_ENABLED='False')
import torch,numpy as np,pandas as pd
from scipy.special import expit,logit
from kindify_history import HistoryStore
from kindify_predict import prep
from kindify_ensemble import CONFIG,NAMES,combine
import kindify_extras as X
torch.set_num_threads(3)
out=Path('reports/indirect')
out.mkdir(exist_ok=True,parents=True)

def trace(k,text,result):
    clean=X.normalize(text)
    sent,route=X.to_arabic(clean)
    t=prep(sent,**k.b['prep'])
    d=dict(original=text,clean=clean,route=route,prepared=t,results=result,max_length=k.b['max_length'])
    for key,tok in [('base',k.tok),('S4',k.ft_tok)]:
        e=tok([t],return_tensors='pt')
        d[key]=dict(tokens=tok.convert_ids_to_tokens(e.input_ids[0].tolist()),mask=e.attention_mask[0].tolist())
    with torch.inference_mode():
        d['logits']=k.ft(**e.to(k.device)).logits[0].tolist()
    assert abs(expit(d['logits'][1]-d['logits'][0])-result['MARBERTv2']['score'])<1e-5
    word=k.b['word_vec'].transform([t])
    char=k.b['char_vec'].transform([t])
    emb=k.b['marbert_scaler'].transform(k._embed([t]))/np.sqrt(768)
    for name in NAMES[:2]:
        m=k.b['models'][name]
        c=m['clf'].coef_.reshape(-1)
        i=word.shape[1]; j=i+char.shape[1]
        blocks=dict(intercept=float(m['clf'].intercept_[0]),word=float((word@c[:i])[0]),char=float((char@c[i:j])[0]),embedding=float((emb@c[j:])[0]*m['alpha']))
        total=sum(blocks.values())
        assert np.isclose(expit(total) if name=='LR' else total,result[name]['score'],atol=1e-5)
        d[name]=dict(blocks=blocks,total=total,terms={str(k.b['word_vec'].get_feature_names_out()[idx]):float(c[idx]*v) for idx,v in zip(word.indices,word.data)})
    d['calibrated']={}
    for n,(a,b) in zip(NAMES,CONFIG['calibration']):
        v=result[n]['score']
        z=v if n=='SVM' else logit(np.clip(v,1e-6,1-1e-6))
        d['calibrated'][n]=float(expit(a*z+b))
    assert result['blend']==combine({n:result[n] for n in NAMES},k.ft_dir.name)
    return d

def main():
    with tempfile.TemporaryDirectory() as tmp:
        store=HistoryStore(Path(tmp)/'trace.sqlite3')
        with patch('kindify_history.HistoryStore',lambda:store):
            import app
        k=app.get_predictor()
        assert k.ft_dir.name=='marbert_S4'
        traces=[]
        for t in Path(sys.argv[1]).read_text('utf-8-sig').splitlines():
            if not t.strip(): continue
            html=app.classify(t)
            assert 'kf-grid' in html,ascii(html[:150])
            row=store.list_runs()[0]
            assert row['input_text']==t
            traces.append(trace(k,t,row['results']))
        (out/'trace.json').write_text(json.dumps(traces,ensure_ascii=False,indent=2),'utf8')
        df=pd.read_csv('retraining/data/pairs_all.csv')
        df=df[(df.split=='validation')&(df.category=='indirect')].copy()
        assert df.groupby('pair_id').label.apply(lambda z:sorted(z)==[0,1]).all()
        texts=[X.to_arabic(X.normalize(t))[0] for t in df.text]
        rows=k.predict(texts)
        for r in rows:r['blend']=combine(r,k.ft_dir.name)
        stats=[]
        for n in (*NAMES,'blend'):
            df[n]=[int(r[n]['toxic']) for r in rows]
            df[n+'_score']=[r[n]['score'] for r in rows]
            for dialect,g in [('all',df),*df.groupby('dialect')]:
                p=g.pivot(index='pair_id',columns='label',values=n)
                s=g.pivot(index='pair_id',columns='label',values=n+'_score')
                stats.append([n,dialect,len(p),p[1].sum(),p[0].sum(),((p[1]==1)&(p[0]==0)).sum(),(s[1]>s[0]).sum()])
        df.to_csv(out/'predictions.csv',index=False,encoding='utf-8-sig')
        summary=pd.DataFrame(stats,columns=['model','dialect','pairs','TP','FP','both_correct','toxic_ranked_higher'])
        summary.to_csv(out/'summary.csv',index=False)
        print(summary.to_string(index=False))
if __name__=='__main__': main()
