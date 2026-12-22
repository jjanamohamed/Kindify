"""Build the single final Colab notebook from validated source cells."""
from __future__ import annotations
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "Kindify_Final_Retraining_Colab.ipynb"
CELLS = []

def md(source): CELLS.append(("markdown", source))
def py(source): CELLS.append(("code", source))

md(r'''# Kindify Final Retraining: pinned HAYAA, leakage checks, S4 vs fresh MARBERTv2

This notebook prepares a separate experiment using the pinned current HAYAA revision. It preserves S4, J11, the hybrid bundle, and raw datasets. It does not use the previously inspected 200-case challenge for training or threshold selection; challenge/development texts and near variants are excluded. Unapproved HAYAA decisions and conflict keys are excluded from training rather than relabeled.

## Before running

1. Create `MyDrive/KindifyResearch/` and upload `kindify_submission_candidate.zip` there. The archive contains project code, S4, LR/SVM bundle, corrected pairs, and review records.
2. If available, add a **new, never-inspected real-comment evaluation set** as `retraining/challenge/independent_eval_annotated.csv` in the extracted project before data preparation. Required columns: `text,label,dialect,category`; use `retraining/data/ANNOTATION_GUIDELINES.md`. Do not reuse the inspected 200-case suite.
3. In Colab choose Runtime → Change runtime type → T4 GPU, then run cells in order. The checkpoints persist in Drive. If disconnected, rerun the training cell to resume the latest checkpoint.

Experiments compare continued S4 + cross-entropy, continued S4 + moderated class weights, and fresh pinned MARBERTv2 + cross-entropy. Early stopping, checkpoint selection, and threshold selection use validation only. The pinned current HAYAA test is read only for final metrics. The old challenge is not loaded.''')

py(r'''import sys, subprocess
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
    'transformers==4.46.3', 'datasets==3.2.0', 'accelerate==1.2.1',
    'safetensors>=0.4,<1', 'sentencepiece>=0.2,<1', 'scikit-learn==1.9.1',
    'pandas>=2.1,<3', 'pyarrow>=16,<20', 'scipy>=1.11,<2', 'joblib>=1.3,<2'])
print('Compatible dependencies installed; retain Colab CUDA PyTorch.')''')

py(r'''from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import zipfile, shutil, os, json, random, time, gc, re
import numpy as np, pandas as pd, torch
DRIVE_ROOT=Path('/content/drive/MyDrive/KindifyResearch')
PROJECT_ZIP=DRIVE_ROOT/'kindify_submission_candidate.zip'
PROJECT_ROOT=DRIVE_ROOT/'kindify_submission_candidate'
if not PROJECT_ZIP.is_file(): raise FileNotFoundError(f'Upload {PROJECT_ZIP}')
PROJECT_ROOT.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(PROJECT_ZIP) as z: z.extractall(PROJECT_ROOT)
os.environ['KINDIFY_MODEL_ROOT']=str(PROJECT_ROOT)
import sys; sys.path.insert(0,str(PROJECT_ROOT))
SEED=42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
print('Torch',torch.__version__,'CUDA',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
if not torch.cuda.is_available(): raise RuntimeError('Choose a Colab GPU runtime before training.')''')

py(r'''from huggingface_hub import hf_hub_download
DATA_REVISION='0750d0d24c0b6a3fe9542a41e0ade38b3fb4d370'
RAW=PROJECT_ROOT/'retraining'/'data'/f'hayaa_source_{DATA_REVISION}'; RAW.mkdir(parents=True,exist_ok=True)
for split in ('train','val','test'):
    path=RAW/f'{split}.parquet'
    if not path.is_file():
        cached=hf_hub_download(repo_id='youssefreda9/HAYAA',repo_type='dataset',filename=f'{split}.parquet',revision=DATA_REVISION)
        shutil.copy2(cached,path)
    print(split,path.stat().st_size)
prep_script=PROJECT_ROOT/'retraining'/'prepare_current_revision.py'
subprocess.check_call([sys.executable,str(prep_script)],cwd=PROJECT_ROOT)
EXP=PROJECT_ROOT/'retraining'/'data'/f'current_revision_experiment_{DATA_REVISION}'
preflight=json.loads((EXP/'preparation_report.json').read_text())
print(json.dumps(preflight,indent=2,ensure_ascii=False))
assert preflight['challenge_inputs_used_for_fit_or_selection']==0
assert preflight['historical_clean_v1_recovered'] is False
train_df=pd.read_parquet(EXP/'train.parquet'); val_df=pd.read_parquet(EXP/'validation.parquet'); test_df=pd.read_parquet(EXP/'test.parquet')
display(train_df.groupby(['origin','label']).size().rename('rows').reset_index())
src=pd.read_csv(EXP/'source_label_counts.csv')
pv=src[src.split.eq('train')].pivot_table(index='source',columns='label',values='rows',aggfunc='sum',fill_value=0)
pv['n']=pv.sum(axis=1); pv['toxic_share']=pv.get(1,0)/pv.n
display(pv.sort_values('n',ascending=False).head(20).reset_index())
print('Review queues:',*[p.name for p in EXP.glob('*review_queue.csv')])''')

md(r'''## Data decisions and human review

The preparation script follows the saved M2/M3 duplicate-key order on the pinned current revision; it does not claim that revision is historical `clean_v1`. It exports the 117 conflict groups, 91 historical action/exclusion hashes, and three pair-boundary cases for review. All 65 matched but unapproved decision hashes are excluded from current training; 26 hashes are absent from this revision. No proposed new label is applied. The 494 pair file is checked for labels, pair/group split integrity, and the corrections to pair IDs 460/461. Only training-split pairs that pass leakage checks are included, atomically by pair.

The notebook continues with unresolved records excluded. See `retraining/data/ANNOTATION_GUIDELINES.md` before approving any queued decisions.''')

py(r'''# Memory-bounded 5-fold OOF triage on a fixed 60k HAYAA-only sample. No automatic relabeling.
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import StratifiedGroupKFold
audit=train_df[train_df.origin.eq('HAYAA_current_revision')].copy()
sample=audit.sample(n=min(60000,len(audit)),random_state=SEED).reset_index(drop=True)
hv=HashingVectorizer(analyzer='char',ngram_range=(3,5),n_features=2**20,alternate_sign=False,norm='l2',lowercase=False)
cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED); oof=np.full(len(sample),np.nan,dtype=np.float32)
for fold,(fit_idx,hold_idx) in enumerate(cv.split(sample.text,sample.label,groups=sample.key),1):
    clf=SGDClassifier(loss='log_loss',alpha=1e-5,random_state=SEED+fold,average=True); first=True
    for epoch in range(3):
        order=np.random.default_rng(SEED+fold*10+epoch).permutation(fit_idx)
        for st in range(0,len(order),2000):
            ix=order[st:st+2000]; X=hv.transform(sample.text.iloc[ix].astype(str)); y=sample.label.iloc[ix].to_numpy()
            clf.partial_fit(X,y,classes=np.array([0,1]) if first else None,sample_weight=np.where(y==1,1.5,1.0)); first=False
    oof[hold_idx]=clf.predict_proba(hv.transform(sample.text.iloc[hold_idx].astype(str)))[:,1]
    print('OOF fold',fold,'/5 complete')
sample['oof_p_toxic']=oof; sample['oof_prediction']=(oof>=.5).astype('int8')
sample['oof_disagrees_with_label']=sample.oof_prediction.ne(sample.label)
sample['priority']=sample.oof_disagrees_with_label.astype(float)+np.abs(oof-.5)
sus=sample.sort_values('priority',ascending=False).head(1000).copy()
from kindify_predict import Kindify
historical=Kindify()
model_rows=[]
for st in range(0,len(sus),128): model_rows.extend(historical.predict(sus.text.iloc[st:st+128].astype(str).tolist()))
for name in ('LR','SVM','MARBERTv2'):
    sus[name+'_prediction']=[int(r[name]['toxic']) for r in model_rows]
    sus[name+'_score']=[float(r[name]['score']) for r in model_rows]
sus['historical_model_disagreement_with_oof']=sus.MARBERTv2_prediction.ne(sus.oof_prediction)
sus['model_disagreement_note']='S4 is not out-of-fold; advisory for human triage only, never a relabel.'
sus.to_csv(EXP/'oof_suspicious_examples.csv',index=False,encoding='utf-8-sig')
del historical; gc.collect(); torch.cuda.empty_cache()
display(sample.groupby(['label','oof_disagrees_with_label']).size().rename('rows').reset_index())
print('OOF examples are review candidates only:',EXP/'oof_suspicious_examples.csv')''')

md(r'''## Training plan and compute budget

The comparison is S4 continuation with ordinary cross-entropy, S4 continuation with square-root inverse-frequency class weights, and fresh pinned MARBERTv2 with ordinary cross-entropy. This measures class weighting rather than assuming it helps. The default uses at most 100,000 HAYAA training rows, sampled within label/source groups, plus leakage-checked reviewed synthetic pair-training rows repeated four times. Set `MAX_HAYAA_ROWS=None` only if GPU time/storage allow. Each run saves full resume state to Drive. Trainer progress bars show step ETA.''')

py(r'''from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, TrainingArguments, EarlyStoppingCallback
from transformers.trainer_utils import get_last_checkpoint
from transformers import set_seed as hf_set_seed
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, precision_recall_curve
import matplotlib.pyplot as plt

BASE_ID='UBC-NLP/MARBERTv2'; SAFE_REV='6f218da63c9249f14dedc87cde07fdb374bf7094'
TOKENIZER_REV='fe88db9db8ccdb0c4e1627495f405c44a5f89066'
S4_DIR=PROJECT_ROOT/'milestone3'/'kindify_m3'/'models'/'marbert_S4'
TOKENIZER=AutoTokenizer.from_pretrained(BASE_ID,revision=TOKENIZER_REV)
def prep_text(x): return re.sub(r'\s+',' ',re.sub('[أإآٱ]','ا',str(x)).replace('ى','ي')).strip()
MAX_HAYAA_ROWS=100000; PAIR_REPEAT=4; MAX_LENGTH=128; EPOCHS=3; BATCH=16
PRECISION_FLOOR=.85; WEIGHT_DECAY=.01
hayaa=train_df[train_df.origin.eq('HAYAA_current_revision')].copy()
if MAX_HAYAA_ROWS is not None and len(hayaa)>MAX_HAYAA_ROWS:
    rate=MAX_HAYAA_ROWS/len(hayaa); parts=[]
    groups=hayaa.assign(_source=hayaa.source.fillna('unknown').astype(str)).groupby(['label','_source'],dropna=False)
    for _,g in groups:
        n=min(len(g),max(1,round(len(g)*rate)))
        parts.append(g.sample(n=n,random_state=SEED))
    hayaa=pd.concat(parts,ignore_index=True).drop(columns='_source')
pairs=train_df[train_df.origin.eq('synthetic_pair')].copy()
train_work=pd.concat([hayaa,pd.concat([pairs]*PAIR_REPEAT,ignore_index=True)],ignore_index=True).sample(frac=1,random_state=SEED).reset_index(drop=True)
print('Fit rows:',len(train_work),'HAYAA rows:',len(hayaa),'synthetic pair presentations:',len(pairs)*PAIR_REPEAT)
print('Source fields are composite source metadata, not dialect gold labels.')
length_sample=train_work.text.sample(n=min(4000,len(train_work)),random_state=SEED).astype(str).tolist()
lengths=np.array([len(x) for x in TOKENIZER(length_sample,truncation=False)['input_ids']])
print('Train sample token p50/p95/max:',np.percentile(lengths,[50,95]).tolist(),int(lengths.max()),
      'fraction over max_length=128:',float((lengths>MAX_LENGTH).mean()))
print('Negation and punctuation are preserved; the app normalizer removes only documented non-text noise before this M3 normalization.')

def make_ds(frame):
    ds=Dataset.from_pandas(frame[['text','label']].rename(columns={'label':'labels'}),preserve_index=False)
    def enc(b): return TOKENIZER([prep_text(x) for x in b['text']],truncation=True,max_length=MAX_LENGTH)
    return ds.map(enc,batched=True,remove_columns=['text'])
train_ds=make_ds(train_work); val_ds=make_ds(val_df)
collator=DataCollatorWithPadding(TOKENIZER,pad_to_multiple_of=8)
def compute_metrics(pred):
    logits,y=pred; p=torch.softmax(torch.tensor(logits),dim=-1).numpy()[:,1]; z=(p>=.5).astype(int)
    return {'macro_f1':f1_score(y,z,average='macro',zero_division=0),'toxic_precision':precision_score(y,z,zero_division=0),
            'toxic_recall':recall_score(y,z,zero_division=0),'toxic_f1':f1_score(y,z,zero_division=0),'accuracy':accuracy_score(y,z)}
def threshold_at_precision(y,p,floor=.85):
    pr,rc,th=precision_recall_curve(y,p); f=2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-12)
    eligible=np.flatnonzero(pr[:-1]>=floor)
    if len(eligible): i=max(eligible,key=lambda j:(rc[j],f[j],th[j])); met=True
    else: i=int(np.argmax(f)); met=False
    return float(th[i]),met
class WeightedTrainer(Trainer):
    def __init__(self,*args,class_weights=None,**kwargs): super().__init__(*args,**kwargs); self.class_weights=class_weights
    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        labels=inputs['labels'].long(); out=model(**{k:v for k,v in inputs.items() if k!='labels'})
        loss=torch.nn.functional.cross_entropy(out.logits.float(),labels,weight=None if self.class_weights is None else self.class_weights.to(out.logits.device))
        return (loss,out) if return_outputs else loss
counts=np.bincount(train_work.label.to_numpy(),minlength=2)
weights=np.sqrt(counts.sum()/(2*np.maximum(counts,1))).astype('float32'); weights/=weights.mean()
print('Train labels',counts.tolist(),'moderated weights',weights.tolist())
RUNS=[('s4_ce','s4',False,1e-5),('s4_weighted','s4',True,1e-5),('fresh_ce','fresh',False,2e-5)]
RUN_ROOT=DRIVE_ROOT/'checkpoints'/'Kindify_MARBERT_Improved'; RUN_ROOT.mkdir(parents=True,exist_ok=True)
validation={}; histories={}
for name,start,weighted,lr in RUNS:
    print('\n===',name,'==='); hf_set_seed(SEED); run=RUN_ROOT/name
    model=(AutoModelForSequenceClassification.from_pretrained(S4_DIR,num_labels=2) if start=='s4' else
           AutoModelForSequenceClassification.from_pretrained(BASE_ID,revision=SAFE_REV,use_safetensors=True,num_labels=2,
               id2label={0:'Safe',1:'Toxic'},label2id={'Safe':0,'Toxic':1}))
    args=TrainingArguments(output_dir=str(run),num_train_epochs=EPOCHS,learning_rate=lr,weight_decay=WEIGHT_DECAY,
        warmup_ratio=.06,per_device_train_batch_size=BATCH,per_device_eval_batch_size=32,gradient_accumulation_steps=2,
        eval_strategy='epoch',save_strategy='epoch',logging_strategy='steps',logging_steps=100,save_total_limit=2,
        load_best_model_at_end=True,metric_for_best_model='eval_macro_f1',greater_is_better=True,fp16=True,
        report_to='none',dataloader_num_workers=2,seed=SEED,data_seed=SEED,save_safetensors=True)
    opts={'class_weights':torch.tensor(weights)} if weighted else {}
    trainer=WeightedTrainer(model=model,args=args,train_dataset=train_ds,eval_dataset=val_ds,tokenizer=TOKENIZER,
        data_collator=collator,compute_metrics=compute_metrics,callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],**opts)
    last=get_last_checkpoint(str(run)) if run.exists() else None
    trainer.train(resume_from_checkpoint=last)
    pred=trainer.predict(val_ds); prob=torch.softmax(torch.tensor(pred.predictions),dim=-1).numpy()[:,1]
    th,floor_met=threshold_at_precision(val_df.label.to_numpy(),prob,PRECISION_FLOOR); yhat=(prob>=th).astype(int)
    metrics={'threshold':th,'precision_floor_met':floor_met,'accuracy':float(accuracy_score(val_df.label,yhat)),
        'toxic_precision':float(precision_score(val_df.label,yhat,zero_division=0)),'toxic_recall':float(recall_score(val_df.label,yhat,zero_division=0)),
        'toxic_f1':float(f1_score(val_df.label,yhat,zero_division=0)),'macro_f1':float(f1_score(val_df.label,yhat,average='macro',zero_division=0)),
        'confusion_tn_fp_fn_tp':confusion_matrix(val_df.label,yhat,labels=[0,1]).ravel().tolist(),
        'start':start,'weighted_loss':weighted,'learning_rate':lr,'fit_rows':len(train_work)}
    best=run/'best_model'; trainer.save_model(str(best)); TOKENIZER.save_pretrained(best)
    metrics['best_checkpoint']=str(best); validation[name]=metrics; histories[name]=trainer.state.log_history
    (run/'validation_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    del trainer,model; gc.collect(); torch.cuda.empty_cache()
print(json.dumps(validation,indent=2))
best_name=max(validation,key=lambda n:(validation[n]['precision_floor_met'],validation[n]['macro_f1'],validation[n]['toxic_recall']))
print('Selected on validation only:',best_name)''')

py(r'''fig,ax=plt.subplots(1,2,figsize=(14,4))
for name,logs in histories.items():
    tr=[(r['epoch'],r['loss']) for r in logs if 'loss' in r and 'epoch' in r]
    ev=[(r['epoch'],r['eval_loss']) for r in logs if 'eval_loss' in r and 'epoch' in r]
    if tr: ax[0].plot(*zip(*tr),marker='.',label=name+' train')
    if ev: ax[0].plot(*zip(*ev),marker='o',label=name+' val')
    ax[1].scatter(validation[name]['toxic_recall'],validation[name]['toxic_precision'],label=name+' macroF1='+str(round(validation[name]['macro_f1'],3)))
ax[0].set(title='Train/validation loss',xlabel='Epoch',ylabel='Loss'); ax[0].legend()
ax[1].axhline(PRECISION_FLOOR,color='gray',linestyle='--'); ax[1].set(title='Validation at precision-constrained threshold',xlabel='Toxic recall',ylabel='Toxic precision'); ax[1].legend()
plt.show()''')

md(r'''## Final evaluation and packaging

The next cell freezes the validation-selected model first. It then compares LR, SVM, current app S4, and the new model on the same pinned-current HAYAA test set. These test results do not change model/threshold choice. Per-dialect/category metrics require the fresh human-annotated file; source-tag results are reported separately and are not called dialect metrics.''')

py(r'''from kindify_predict import Kindify
baseline=Kindify()
y_test=test_df.label.to_numpy(); test_texts=test_df.text.astype(str).tolist()
baseline_scores={k:[] for k in ('LR','SVM','MARBERTv2')}; baseline_thresholds={}
for st in range(0,len(test_texts),256):
    out=baseline.predict(test_texts[st:st+256])
    if not baseline_thresholds: baseline_thresholds={k:float(out[0][k]['threshold']) for k in baseline_scores}
    for k in baseline_scores: baseline_scores[k].extend([r[k]['score'] for r in out])
baseline_scores={k:np.asarray(v) for k,v in baseline_scores.items()}

def transformer_probs(model_dir,frame):
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    net=AutoModelForSequenceClassification.from_pretrained(model_dir,local_files_only=True).cuda().eval(); out=[]
    with torch.inference_mode():
        for st in range(0,len(frame),128):
            x=[prep_text(t) for t in frame.text.iloc[st:st+128]]
            batch=tok(x,padding=True,truncation=True,max_length=MAX_LENGTH,return_tensors='pt').to('cuda')
            out.extend(torch.softmax(net(**batch).logits.float(),-1)[:,1].cpu().tolist())
    del net; torch.cuda.empty_cache(); return np.asarray(out)

def metrics_row(y,s,th):
    pred=(s>=th).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(y,pred)),'toxic_precision':float(precision_score(y,pred,zero_division=0)),
        'toxic_recall':float(recall_score(y,pred,zero_division=0)),'toxic_f1':float(f1_score(y,pred,zero_division=0)),
        'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
        'weighted_f1':float(f1_score(y,pred,average='weighted',zero_division=0)),
        'false_positives':int(fp),'false_negatives':int(fn),'confusion_tn_fp_fn_tp':[int(tn),int(fp),int(fn),int(tp)]}

new_dir=Path(validation[best_name]['best_checkpoint']); new_scores=transformer_probs(new_dir,test_df)
new_threshold=float(validation[best_name]['threshold'])
test_scores={**baseline_scores,'Kindify_MARBERT_Improved':new_scores}
thresholds={**baseline_thresholds,'Kindify_MARBERT_Improved':new_threshold}
test_results={name:{'threshold':float(thresholds[name]),**metrics_row(y_test,s,thresholds[name])} for name,s in test_scores.items()}
print('Pinned-current HAYAA test only; not used for model/threshold selection')
print(json.dumps(test_results,indent=2))
for name,s in test_scores.items():
    print('\n',name,'\n',classification_report(y_test,(s>=thresholds[name]).astype(int),target_names=['Safe','Toxic'],zero_division=0))
(EXP/'current_hayaa_test_metrics.json').write_text(json.dumps(test_results,indent=2)+'\n')
src=test_df[['source','label']].copy(); src['pred']=(new_scores>=new_threshold).astype(int)
rows=[]
for source,g in src.groupby('source',dropna=False):
    if len(g)>=100: rows.append({'source':source,'n':len(g),'toxic_recall':float(recall_score(g.label,g.pred,zero_division=0))})
pd.DataFrame(rows).sort_values('n',ascending=False).to_csv(EXP/'improved_test_by_source.csv',index=False)
print('Per-source metrics saved; source tags are not reliable dialect labels.')''')

py(r'''independent_path=PROJECT_ROOT/'retraining'/'challenge'/'independent_eval_annotated.csv'
if not independent_path.is_file():
    print('Independent new evaluation BLOCKED: fill the fresh 200-row template with unseen, adjudicated real comments before retraining. No old challenge metrics are substituted.')
else:
    indep=pd.read_csv(independent_path,encoding='utf-8-sig')
    assert {'text','label','dialect','category'}.issubset(indep.columns)
    assert len(indep)>=200 and indep.text.notna().all() and indep.text.is_unique
    assert indep.label.notna().all() and set(indep.label.unique()).issubset({0,1})
    scores={k:[] for k in ('LR','SVM','MARBERTv2')}
    for st in range(0,len(indep),128):
        out=baseline.predict(indep.text.iloc[st:st+128].astype(str).tolist())
        for k in scores: scores[k].extend([r[k]['score'] for r in out])
    scores={k:np.asarray(v) for k,v in scores.items()}; scores['Kindify_MARBERT_Improved']=transformer_probs(new_dir,indep)
    reports=[]
    for name,s in scores.items():
        th=thresholds[name]
        reports.append({'model':name,'group_by':'overall','group':'all','n':len(indep),**metrics_row(indep.label.to_numpy(),s,th)})
        for col in ('dialect','category'):
            for group,ix in indep.groupby(col).groups.items():
                ix=np.asarray(list(ix)); reports.append({'model':name,'group_by':col,'group':group,'n':len(ix),**metrics_row(indep.label.iloc[ix].to_numpy(),s[ix],th)})
    pd.DataFrame(reports).to_csv(EXP/'independent_eval_by_dialect_category.csv',index=False)
    print('Independent per-dialect/category results saved; this file was not used for fitting or selection.')''')

py(r'''# Persist a separate artifact; never replace an existing export or original checkpoint.
import zipfile
package=DRIVE_ROOT/'Kindify_MARBERT_Improved_candidate'
archive=DRIVE_ROOT/'Kindify_MARBERT_Improved.zip'
if package.exists() or archive.exists(): raise FileExistsError('Rename the previous improved export in Drive before creating a new one.')
package.mkdir(parents=True)
for p in new_dir.iterdir():
    if p.is_file(): shutil.copy2(p,package/p.name)
shutil.copy2(new_dir.parent/'validation_metrics.json',package/'validation_metrics.json')
threshold_json={'threshold':new_threshold,'score_type':'probability','positive_label':'Toxic',
    'validation_precision_floor':PRECISION_FLOOR,'precision_floor_met':validation[best_name]['precision_floor_met'],
    'selected_variant':best_name,'dataset_revision':DATA_REVISION,'max_length':MAX_LENGTH,
    'preprocessing':'M3 Alef normalization; ى to ي; punctuation and negation preserved',
    'threshold_selection':'validation only'}
(package/'threshold.json').write_text(json.dumps(threshold_json,indent=2)+'\n')
(package/'kindify_threshold.json').write_text(json.dumps(threshold_json,indent=2)+'\n')
result={'selected_variant':best_name,'validation':validation,'current_hayaa_test':test_results,
        'data_preparation':preflight,'new_independent_eval_available':independent_path.is_file()}
(package/'evaluation_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
(package/'INTEGRATION.md').write_text("# Kindify_MARBERT_Improved integration\\n\\nKeep original S4/J11 and hybrid artifacts. Review evaluation_metrics.json before integration. Extract this ZIP into `retraining/outputs/Kindify_MARBERT_Improved`; the app checks that validated-model folder before J11 and S4, and falls back to S4 when it is absent. Then run all unit and direct-vs-app regression tests. This ZIP contains model.safetensors, config, tokenizer, and validation-selected threshold.\\n")
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in package.rglob('*'):
        if p.is_file(): z.write(p,p.relative_to(package))
print('Download:',archive,'bytes',archive.stat().st_size)
print('Selected using validation only:',best_name)
print(json.dumps(validation[best_name],indent=2))''')

md(r'''## Interpretation and required human decisions

The old challenge is a diagnostic only and cannot choose a model/threshold. The experiment tests continued vs fresh fine-tuning and moderated weighting; none is presumed beneficial. HAYAA has source metadata but not reliable dialect labels, so its source summary is not per-dialect performance.

Manual work still required: (1) two dialect-aware reviewers adjudicate the 117 conflict groups and 17 context-sensitive historical decisions; (2) recover the 26 missing historical texts from the original revision or document them as unavailable; (3) annotate a fresh unseen real-comment evaluation set if truly new independent per-dialect/category metrics are required. Unresolved records stay excluded and do not block the experiment. Do not claim the 90/85/85/85 goals unless measured results meet them.''')

cells=[]
for kind,source in CELLS:
    cells.append({'cell_type':kind,'metadata':{},'source':source.splitlines(keepends=True),
                  **({'execution_count':None,'outputs':[]} if kind=='code' else {})})
doc={'cells':cells,'metadata':{'colab':{'gpuType':'T4','provenance':[]},
     'kernelspec':{'display_name':'Python 3','name':'python3','language':'python'},
     'language_info':{'name':'python','version':'3.10+'}},'nbformat':4,'nbformat_minor':5}
OUT.write_text(json.dumps(doc,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
print(OUT)


