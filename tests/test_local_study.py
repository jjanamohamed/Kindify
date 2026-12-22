import tempfile
import unittest
from pathlib import Path
import pandas as pd
from research.local_review import agreement
from research.local_fit import metrics
from research.local_prepare import contrast,key

class LocalChecks(unittest.TestCase):
    def test_balanced_metrics(self):
        m=metrics([0,0,0,1],[0,1,0,1])
        self.assertEqual((m['FP'],m['FN']),(1,0))
        self.assertAlmostEqual(m['balanced'],5/6)

    def test_blind_protocol(self):
        with tempfile.TemporaryDirectory() as folder:
            a,b=[Path(folder)/p for p in ('a.csv','b.csv')]
            d=pd.DataFrame(dict(id=['x','y','z'],text=['a','b','c'],label=['0','1','Context'],rationale=['fixture']*3))
            d.to_csv(a,index=False)
            d.iloc[::-1].to_csv(b,index=False)
            self.assertEqual(agreement(a,b)['binary_both']['kappa'],1)
            d.loc[1,'label']=''
            d.to_csv(b,index=False)
            with self.assertRaises(ValueError):agreement(a,b)
            d['label']='0'
            d.to_csv(a,index=False)
            d.to_csv(b,index=False)
            self.assertIsNone(agreement(a,b)['all']['kappa'])

    def test_synthetic_pairs(self):
        d=contrast()
        self.assertEqual(d.text.map(key).nunique(),len(d))
        self.assertTrue(d.groupby('group').label.nunique().eq(2).all())
        self.assertEqual(d.dialect.nunique(),5)
