"""Read-only sensitivity analysis. No parameter selection or model writes."""
from research.frozen_compare import OUT, NAMES, features, split_masks
from kindify_ensemble import CONFIG
from scipy.special import expit
import pandas as pd
import numpy as np

d=pd.read_csv(OUT/'scores.csv')
_,_,check=split_masks(d)
p=OUT.parent/'indirect'
pairs=pd.read_csv(p/'predictions.csv')
a,b=np.array(CONFIG['calibration']).T
rows=[]
for group,y,x in [('HAYAA validation',d.label.values[check],d[['current'+n for n in NAMES]].values[check]),
                  ('indirect validation',pairs.label.values,pairs[[n+'_score' for n in NAMES]].values)]:
    probs=expit(features(x)*a+b)
    for name,w in [('current',CONFIG['weights']),('equal',[1/3]*3),('linear only',[.5,.5,0])]:
        s=probs@w
        for factor in ([1,.75,.5,.25,.125] if name=='current' else [1]):
            t=CONFIG['threshold']*factor
            z=s>=t
            rows.append([group,name,factor,t,int(sum(z&(y==1))),int(sum(z&(y==0))),int(sum(~z&(y==1))),int(sum(~z&(y==0)))])
df=pd.DataFrame(rows,columns=['data','weights','cutoff_fraction','threshold','TP','FP','FN','TN'])
print(df.to_string(index=False))
df.to_csv(p/'sensitivity.csv',index=False)
# Text-only diagnostic subset, excluding unrelated categories like appearance.
sub=pairs[pairs.pair_id.isin([1,12,31,41,128,144,145,175,178,179,233,288,324,361,366,367,370,456])]
sub.to_csv(p/'competence_and_worth.csv',index=False,encoding='utf-8-sig')
print(sub.groupby('label')[[*NAMES,'blend']].sum())
