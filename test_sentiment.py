import unittest
import pandas as pd
from sentiment import prepare,normalise,indices
class Tests(unittest.TestCase):
    def test_prepare(self):
        raw=pd.DataFrame({"star_rating":[1,5,3,4,5,2,5],"review_body":["not good","not good","neutral","Great"," great ","bad",""],"customer_id":["a","b","c","d","e","f","g"]})
        f,q=prepare(raw);self.assertEqual(q["neutral_rating"],1);self.assertEqual(q["conflicting_text_rows"],2);self.assertEqual(q["duplicate_text_rows"],1);self.assertEqual(len(f),2)
    def test_normalisation(self):
        self.assertEqual(normalise(" NOT good!  "), "not good!")
        self.assertIn("EMAIL",normalise("contact x@example.org"))
    def test_html_and_entities(self):
        self.assertEqual(normalise("Not<br />good &amp; slow!"),"not good & slow!")
        self.assertEqual(normalise("&#34;Works&#34;"),'"works"')
    def test_models_have_negative_probability(self):
        from sentiment import models
        for name, model in models().items():
            model.fit(["excellent tablet"]*4+["broken tablet"]*4,["positive"]*4+["negative"]*4)
            self.assertIn("negative",model.classes_)
            self.assertEqual(model.predict_proba(["broken tablet"]).shape,(1,2))
    def test_customer_disjoint(self):
        f=pd.DataFrame([{"text":f"review {i} {j}","group":str(i),"label":label} for i in range(20) for j,label in enumerate(["positive","negative"])])
        tr,te=indices(f);self.assertFalse(set(f.group.iloc[tr])&set(f.group.iloc[te]))
    def test_triage_counts_and_undefined_precision(self):
        from triage import triage
        y = [True, True, False, False]
        s = [.9, .4, .7, .1]
        r = triage(y, s, .5)
        self.assertEqual([r[k] for k in ["true_positive","false_positive","false_negative","true_negative"]], [1,1,1,1])
        self.assertIsNone(triage(y, s, 1)["precision"])
        with self.assertRaises(ValueError): triage(y, [float("nan")]*4, .5)
    def test_bootstrap_reproducibility(self):
        from triage import bootstrap_triage
        args = ([True,True,False,False],[.9,.4,.7,.1],["a","a","b","c"],.5)
        a = bootstrap_triage(*args, repeats=100)
        self.assertEqual(a, bootstrap_triage(*args, repeats=100))
        self.assertEqual(a["customer_groups"],3)
        self.assertEqual(a["point"]["flagged"],2)
        for v in a["intervals"].values():
            self.assertTrue(0 <= v["lower"] <= v["upper"] <= 1)
    def test_length_cohorts(self):
        from triage import length_breakdown
        r = length_breakdown(["short"]*30+["word "*40]*29,[True]*59,[.9]*59,.5)
        self.assertEqual(len(r),1)
        self.assertEqual(r[0]["reviews"],30)
if __name__=="__main__":unittest.main()
