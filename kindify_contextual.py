"""Inference for the locked CPU experiment. No fitting at application startup."""
from functools import lru_cache
from pathlib import Path
import hashlib
import io
import math
import joblib

ARTIFACT = Path(__file__).resolve().parent / 'local_study' / 'contextual.joblib'
SHA256 = '102fa655c1459f84fc17acc8a2871d7a56f8d7680d16e9168baa47702f2afc99'
LABELS = {'ensemble':'Weighted Ensemble', 'localSVM':'Local SVM',
          'localLR':'Local LR', 'embeddingLR':'Embedding LR'}


@lru_cache(maxsize=1)
def load_mix():
    if not ARTIFACT.is_file():
        raise ValueError('Missing local_study/contextual.joblib')
    data = ARTIFACT.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError('The contextual artifact differs from the validated experiment.')
    return joblib.load(io.BytesIO(data))


def classify(clean, embedding, blend, checkpoint):
    if checkpoint != 'marbert_S4':
        raise ValueError('Contextual Ensemble requires S4.')
    models, config = load_mix()
    parts = {}
    for name, weight in zip(config['order'], config['weights'], strict=True):
        if weight == 0:
            continue
        if name == 'ensemble':
            value = blend['score']
        else:
            model, sigmoid = models[name]
            if list(model.classes_) != [0, 1] or list(sigmoid.classes_) != [0, 1]:
                raise ValueError('Unexpected contextual class mapping.')
            features = embedding if name == 'embeddingLR' else models['tfidf'].transform([clean])
            margin = model.decision_function(features).reshape(-1, 1)
            value = float(sigmoid.predict_proba(margin)[0, 1])
        if not 0 <= value <= 1:
            raise ValueError('Invalid contextual component score.')
        parts[LABELS[name]] = weight * value
    threshold = config['thresholds']['mix']
    score = math.fsum(parts.values())
    return dict(score=score, threshold=threshold, toxic=score >= threshold,
                score_type='probability', contributions=parts)
