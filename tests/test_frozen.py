import unittest
from unittest.mock import patch
import numpy as np
import kindify_extras as X
from research.frozen_compare import features,choose,measures
from research.routing_dev import CASES


class ValidationTests(unittest.TestCase):
    def test_calibration_inputs(self):
        x=np.array([[.5,-3.,.5],[0.,2.,1.]])
        out=features(x)
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out[:,1],x[:,1])
        np.testing.assert_allclose(out[0],[0,-3,0])

    def test_ties(self):
        y=np.array([0,1,1,0])
        s=np.array([.1,.7,.8,.7])
        t=choose(y,s)
        self.assertAlmostEqual(measures(y,s>=t)['utility'],
                               max(measures(y,s>=v)['utility'] for v in s))

    def test_arabic_recovery(self):
        for x,y in [('مش س*ه*ل','مش سهل'),('ده «ك ت ا ب»','ده «كتاب»'),
                    ('مُش كـــــده','مش كده'),('کیف','كيف'),('لا أوافق','لا أوافق'),
                    ('هو قال "لا"','هو قال "لا"'),('كلمتين * هنا','كلمتين * هنا')]:
            self.assertEqual(X.normalize(x),y)

    def test_negation_transcription(self):
        with patch.object(X,'_english_to_arabic',side_effect=AssertionError):
            for x,y in CASES:
                self.assertEqual(X.to_arabic(X.normalize(x))[0],y)

    def test_english_phrase(self):
        with patch.object(X,'_english_to_arabic',return_value='حفل') as mt:
            X.to_arabic('mosh pit')
            mt.assert_called_once_with('mosh pit')

    def test_blend_matches_vectorized_calibration(self):
        from kindify_ensemble import CONFIG, combine, NAMES
        from scipy.special import expit
        x=np.array([[.05,-4.,.8],[.95,3.,.1]])
        a,b=np.array(CONFIG['calibration']).T
        expected=expit(features(x)*a+b)@CONFIG['weights']
        for values,target in zip(x,expected):
            results={n:dict(score=v,score_type='margin' if n=='SVM' else 'probability')
                     for n,v in zip(NAMES,values)}
            out=combine(results,'marbert_S4')
            self.assertAlmostEqual(out['score'],target)
            self.assertEqual(out['toxic'],target>=CONFIG['threshold'])
            with self.assertRaises(ValueError):
                combine(results,'marbert_j11')
            results['SVM']['score_type']='probability'
            with self.assertRaises(ValueError):
                combine(results,'marbert_S4')
