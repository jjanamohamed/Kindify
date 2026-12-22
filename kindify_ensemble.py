"""Post-hoc sigmoid calibration fitted on a disjoint validation fold."""
import json
import math
from pathlib import Path
from scipy.special import expit, logit

PATH = Path(__file__).resolve().parent / 'reports/frozen/recall.json'
NAMES = ('LR','SVM','MARBERTv2')
CONFIG = json.loads(PATH.read_text(encoding='utf8')) if PATH.is_file() else None


def combine(results, checkpoint, config=CONFIG):
    if not config or checkpoint != 'marbert_S4':
        raise ValueError('Weighted Ensemble requires the S4 checkpoint and calibration file.')
    weights = config['weights']
    threshold = config['threshold']
    if not (all(w >= 0 for w in weights) and math.isclose(sum(weights),1) and 0 < threshold < 1):
        raise ValueError('Invalid ensemble weights or threshold.')
    parts = {}
    for name, w, (a,b) in zip(NAMES, weights, config['calibration'], strict=True):
        item = results[name]
        x = float(item['score'])
        margin = name == 'SVM'
        if not math.isfinite(x) or item['score_type'] != ('margin' if margin else 'probability'):
            raise ValueError('Unexpected score for '+name)
        if not margin:
            if not 0 <= x <= 1:
                raise ValueError('Probability outside [0,1]')
            x = logit(min(1-1e-6,max(1e-6,x)))
        if not (math.isfinite(a) and math.isfinite(b) and a>0):
            raise ValueError('Invalid sigmoid calibration.')
        parts[name] = float(w*expit(a*x+b))
    score = sum(parts.values())
    return dict(score=score,threshold=threshold,toxic=score>=threshold,
                score_type='probability',contributions=parts)


def metric_table():
    if not CONFIG:
        return 'Ensemble validation results unavailable.'
    metrics = CONFIG['validation']
    rows = [f"**HAYAA validation · {metrics['LR']['n']} Arabic comments**",
            "Toxic precision, recall and F1. FP and FN count false positives and false negatives. These results cover S4 and the original hybrid models. Live translation and external comments were outside this check.",
            '', '| Model | Accuracy | Precision | Recall | F1 | Macro F1 | FP | FN |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,name in zip((*NAMES,'blend'),('Logistic Regression','Linear SVM','MARBERTv2 S4','Weighted Ensemble')):
        m=metrics[key]
        values=[f'{m[k]:.1%}' for k in ('accuracy','precision','recall','f1','macro')]
        rows.append('| '+' | '.join([name,*values,str(m['FP']),str(m['FN'])])+' |')
    return '\n'.join(rows)
