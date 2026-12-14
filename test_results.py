import unittest,json,pathlib
import pandas as pd
import numpy as np
from bond_sensitivity import price
from sklearn.metrics import roc_auc_score,brier_score_loss,mean_absolute_error
P=pathlib.Path('results')
class Validation(unittest.TestCase):
 def test_bond_par_and_monotonicity(self):
  self.assertAlmostEqual(price(.04),100,places=9)
  self.assertGreater(price(.03),price(.04)); self.assertGreater(price(.04),price(.05))
 def test_credit_metrics_recompute(self):
  result=json.loads((P/'metrics.json').read_text())['credit']
  for name in ['logistic','calibrated_logistic','random_forest']:
   x=pd.read_csv(P/f'credit_{name}_predictions.csv'); self.assertEqual(len(x),300)
   self.assertTrue(x.probability.between(0,1).all());self.assertEqual(x.row.nunique(),300)
   self.assertAlmostEqual(roc_auc_score(x.actual,x.probability),result['models'][name]['test_auc'])
   self.assertAlmostEqual(brier_score_loss(x.actual,x.probability),result['models'][name]['test_brier'])
 def test_selection_is_training_only(self):
  x=json.loads((P/'metrics.json').read_text())['credit'];chosen=min([k for k in x['models'] if k!='baseline'],key=lambda k:x['models'][k]['cv_brier'])
  self.assertEqual(chosen,x['selected_by_training_cv_brier'])
 def test_market_tail_and_coverage(self):
  x=pd.read_csv(P/'market_backtest.csv');m=json.loads((P/'metrics.json').read_text())['market']
  self.assertTrue((x.historical_es>=x.historical_var-1e-12).all())
  self.assertEqual(int((x.loss>x.historical_var).sum()),m['historical_var']['exceptions'])
  self.assertTrue(pd.to_datetime(x.date).is_monotonic_increasing)
 def test_no_market_lookahead(self):
  prices=P/'market_prices.csv'
  if not prices.exists():self.skipTest('Run evaluate.py to obtain local price snapshot')
  p=pd.read_csv(prices,index_col=0);loss=-p.pct_change().dropna().mean(axis=1);x=pd.read_csv(P/'market_backtest.csv')
  for i in [0,100,len(x)-1]:
   self.assertAlmostEqual(loss.iloc[i:i+250].quantile(.975),x.historical_var.iloc[i],places=10)
 def test_ml_metrics(self):
  m=json.loads((P/'ml_metrics.json').read_text());selected=m['selected'];x=pd.read_csv(P/f'ml_{selected}_predictions.csv')
  self.assertEqual(len(x),111); self.assertAlmostEqual(mean_absolute_error(x.actual,x.prediction),m['models'][selected]['test_mae'])
if __name__=='__main__':unittest.main()
