"""Regression benchmark with held-out test data and training-only model selection."""
import json,pathlib
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split,GridSearchCV,KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.inspection import permutation_importance
import pandas as pd

def run():
 data=load_diabetes(as_frame=True); X=data.data;y=data.target
 a,b=train_test_split(np.arange(len(y)),test_size=.25,random_state=42)
 models={'baseline':(DummyRegressor(),{}),'ridge':(make_pipeline(StandardScaler(),Ridge()),{'ridge__alpha':[.1,1,10,100]}),'forest':(RandomForestRegressor(n_estimators=300,random_state=42,n_jobs=-1),{'min_samples_leaf':[3,8,15],'max_features':[.7,1.]})}
 results={}; fitted={};cv=KFold(5,shuffle=True,random_state=42)
 for name,(model,grid) in models.items():
  search=GridSearchCV(model,grid,cv=cv,scoring='neg_mean_absolute_error');search.fit(X.iloc[a],y.iloc[a]);fitted[name]=search
 selected=min((n for n in fitted if n!='baseline'),key=lambda n:-fitted[n].best_score_)
 out=pathlib.Path('results');out.mkdir(exist_ok=True)
 for name,search in fitted.items():
  p=search.predict(X.iloc[b]); results[name]={'cv_mae':-search.best_score_,'test_mae':mean_absolute_error(y.iloc[b],p),'test_rmse':float(np.sqrt(mean_squared_error(y.iloc[b],p))),'test_r2':r2_score(y.iloc[b],p),'parameters':search.best_params_}
  pd.DataFrame({'row':b,'actual':y.iloc[b].values,'prediction':p}).to_csv(out/f'ml_{name}_predictions.csv',index=False)
 imp=permutation_importance(fitted[selected],X.iloc[b],y.iloc[b],scoring='neg_mean_absolute_error',n_repeats=20,random_state=42)
 pd.DataFrame({'feature':X.columns,'importance':imp.importances_mean,'std':imp.importances_std}).to_csv(out/'ml_importance.csv',index=False)
 result={'dataset':'scikit-learn diabetes regression, 442 observations','train':len(a),'test':len(b),'selection':'5-fold training CV MAE; test excluded from selection','selected':selected,'models':results,'mae_improvement_over_baseline':1-results[selected]['test_mae']/results['baseline']['test_mae']}
 (out/'ml_metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
