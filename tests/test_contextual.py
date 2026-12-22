import unittest
from unittest.mock import patch
import numpy as np
import kindify_contextual as context


class ContextualTests(unittest.TestCase):
    def test_saved_components_and_cutoff(self):
        models, cfg=context.load_mix()
        self.assertEqual(cfg['weights'],[.4,0,.2,.4])
        self.assertAlmostEqual(cfg['thresholds']['mix'],.25)
        # Independent reconstruction using the serialized fitted components.
        emb=np.zeros((1,768))
        text="test"
        expected=.4*.3
        for name, x, w in [('localSVM',models['tfidf'].transform([text]),.2),
                           ('embeddingLR',emb,.4)]:
            model, cal=models[name]
            margin=model.decision_function(x)
            expected+=w*cal.predict_proba(margin[:,None])[0,1]
        result=context.classify(text,emb,{'score':.3},'marbert_S4')
        self.assertAlmostEqual(result['score'],expected)
        self.assertEqual(result['toxic'],expected>=cfg['thresholds']['mix'])
        self.assertAlmostEqual(sum(result['contributions'].values()),expected)

    def test_incompatible_checkpoint(self):
        with self.assertRaises(ValueError):
            context.classify('',None,{},'marbert_j11')

    def test_integrity_guard(self):
        with patch.object(context,'SHA256','invalid'):
            with self.assertRaisesRegex(ValueError,'differs'):
                context.load_mix.__wrapped__()
