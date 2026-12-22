from research.frozen_scores import *
import torch
from kindify_predict import Kindify

def distort(t,kind):
    m=re.search(r'(?<!\w)[ء-ي]{4,}(?!\w)',t)
    if not m: return t
    w=m[0]
    v={'space':' '.join(w)+'!','mask':'*'.join(w),'stretch':w[0]*4+w[1:],
       'marks':'ـ'.join(w),'keyboard':w.translate(str.maketrans('كي','کی'))}[kind]
    return t[:m.start()]+v+t[m.end():]

if __name__=='__main__':
    torch.set_num_threads(4)
    d=sample().iloc[800:1600]
    k=Kindify()
    assert k.ft_dir.name=='marbert_S4'
    rows=[]
    for mode in ['space','mask','stretch','marks','keyboard']:
        count=0
        for i,t in d.text.items():
            x=distort(t,mode)
            if x==t: continue
            rows.append((i,mode,x,normalize(x),variants(x)['orthography']))
            count+=1
            if count==80: break
    inputs=sorted({s for row in rows for s in row[2:]},key=len)
    print(len(inputs),flush=True)
    scores={}
    for i in range(0,len(inputs),32):
        batch=inputs[i:i+32]
        scores.update(zip(batch,k._finetuned([__import__('kindify_predict').prep(s) for s in batch])))
    pd.DataFrame([(i,m,*[scores[x] for x in xs],xs[1]!=xs[2]) for i,m,*xs in rows],
        columns=['index','mode','raw','current','candidate','changed']).to_csv(OUT/'stress.csv',index=False)
