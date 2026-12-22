"""Blind review preparation and agreement reporting, no automatic decisions."""
from research.local_prepare import *
from sklearn.metrics import cohen_kappa_score
import argparse
def sheets(frame,name):
    frame=frame.drop_duplicates('text').copy()
    frame['id']=frame.text.map(lambda t:hashlib.sha256(t.encode()).hexdigest()[:20])
    frame.to_csv(P/(name+'_key.csv'),index=False,encoding='utf-8-sig')
    for j in (1,2):
        dest=P/f'{name}_{j}.csv'
        if not dest.exists():
            frame[['id','text']].sample(frac=1,random_state=4071+j).assign(label='',rationale='',dialect='',confidence='').to_csv(dest,index=False,encoding='utf-8-sig')
def agreement(left,right):
    x,y=[pd.read_csv(p,dtype=str,keep_default_na=False).set_index('id',verify_integrity=True).sort_index() for p in (left,right)]
    if not x.index.equals(y.index) or not x.text.equals(y.text) or not len(x):raise ValueError('Review IDs and text must match exactly.')
    labels=['0','1','Context','Uncertain']
    if not all(z.label.isin(labels).all() and z.rationale.str.strip().ne('').all() for z in [x,y]):raise ValueError('Complete both reviews with labels and rationales first.')
    report={}
    for n,m in [('all',x.label.isin(labels)),('binary_both',x.label.isin(labels[:2])&y.label.isin(labels[:2]))]:
        a,b=x.label[m],y.label[m]
        report[n]=dict(n=len(a),agreement=float((a==b).mean()) if len(a) else None,kappa=float(cohen_kappa_score(a,b)) if len(a) and len(set(a)|set(b))>1 else None)
    flags=x.label.ne(y.label)|~x.label.isin(labels[:2])
    x[flags].join(y.add_suffix('_second')).to_csv(Path(left).with_suffix('.adjudicate.csv'),encoding='utf-8-sig')
    Path(left).with_suffix('.agreement.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return report
def prepare():
    c=pd.read_csv(next(Path('retraining/data').glob('hayaa_current_snapshot_conflicts*.csv')))
    groups=[]
    for h,g in c.groupby('dup_key_md5'):
        assert set(g.label)=={0,1}
        tags=[set('|'.join(g.loc[g.label==n,'source_tag']).split('|')) for n in [0,1]]
        typ='identical' if g.text.nunique()==1 else 'normalization' if g.text.map(key).nunique()==1 else 'variant'
        groups.append(dict(group=h,rows=len(g),difference=typ,shared_source=bool(tags[0]&tags[1]),safe_tags='|'.join(sorted(tags[0])),toxic_tags='|'.join(sorted(tags[1])),review='pending'))
    g=pd.DataFrame(groups)
    assert len(g)==117
    g.to_csv(R/'conflict_patterns.csv',index=False)
    sheets(c,'conflict')
    train=pd.read_parquet(DATA/'train.parquet',columns=['text','source','label','origin'])
    f=train[train.text.str.contains('فاشل')&(train.origin=='HAYAA_current_revision')]
    sheets(f,'context')
    f.groupby(['source','label']).size().to_csv(P/'context_counts.csv')
    print(g.groupby(['difference','shared_source']).size(),len(c),c.text.nunique(),f.label.value_counts())
    print(ascii(f.groupby('label').head(3).text.str[:80].tolist()))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--agree',nargs=2)
    args=parser.parse_args()
    if args.agree: print(agreement(*args.agree))
    else:prepare()
