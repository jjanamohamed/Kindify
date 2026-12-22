"""Encode only reference text for decontamination, without labels."""
from research.local_prepare import *
import os
os.environ['HF_HUB_OFFLINE']='1'
import torch
from kindify_predict import Kindify,prep
torch.set_num_threads(3)
stress=Path('reports/diagnostic_inputs.txt').read_text('utf8').splitlines()
for p,col in [('retraining/suite_results_before.csv','input'),('retraining/challenge/development_40.csv','text'),('retraining/challenge/heldout_200.csv','text'),('retraining/suite_results_demo_layer.csv','sent')]:
    stress+=pd.read_csv(p)[col].dropna().tolist()
stress=sorted(set(prep(normalize(t)) for t in stress if re.search('[ء-ي]',str(t))),key=len)
k=Kindify()
np.save(P/'reference.npy',k._embed(stress))
print('stress refs',len(stress))