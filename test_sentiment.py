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
if __name__=="__main__":unittest.main()
