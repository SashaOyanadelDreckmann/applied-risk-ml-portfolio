"""Reproducible educational risk benchmarks; no investment recommendations."""
import json, pathlib, hashlib
import numpy as np
import pandas as pd
from scipy.stats import norm, binomtest
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.inspection import permutation_importance
OUT=pathlib.Path('results'); OUT.mkdir(exist_ok=True)

def credit():
    data=fetch_openml(data_id=31,as_frame=True,parser='auto',data_home='.cache/openml')
    X=data.data; y=(data.target.astype(str)=='bad').astype(int)
    train,test=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=42)
    numeric=X.select_dtypes(include='number').columns.tolist()
    categorical=[c for c in X if c not in numeric]
    prep=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),numeric),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),categorical)])
    metrics={}
    for name,model in [('logistic',LogisticRegression(max_iter=2000,random_state=42)),('calibrated_logistic',CalibratedClassifierCV(LogisticRegression(max_iter=2000,random_state=42),method='sigmoid',cv=3)),('random_forest',RandomForestClassifier(n_estimators=300,min_samples_leaf=10,random_state=42,n_jobs=-1))]:
        pipe=make_pipeline(prep,model)
        if name=='calibrated_logistic':
            pipe=CalibratedClassifierCV(make_pipeline(prep,LogisticRegression(max_iter=2000,random_state=42)),method='sigmoid',cv=3)
        cv=StratifiedKFold(5,shuffle=True,random_state=42)
        oof=cross_val_predict(pipe,X.iloc[train],y.iloc[train],cv=cv,method='predict_proba')[:,1]
        pipe.fit(X.iloc[train],y.iloc[train]); p=pipe.predict_proba(X.iloc[test])[:,1]
        metrics[name]={'cv_brier':brier_score_loss(y.iloc[train],oof),'cv_auc':roc_auc_score(y.iloc[train],oof),'test_auc':roc_auc_score(y.iloc[test],p),'test_average_precision':average_precision_score(y.iloc[test],p),'test_brier':brier_score_loss(y.iloc[test],p)}
        pd.DataFrame({'row':test,'actual':y.iloc[test].values,'probability':p}).to_csv(OUT/f'credit_{name}_predictions.csv',index=False)
        imp=permutation_importance(pipe,X.iloc[test],y.iloc[test],scoring='roc_auc',n_repeats=10,random_state=42)
        pd.DataFrame({'feature':X.columns,'importance':imp.importances_mean}).sort_values('importance',ascending=False).to_csv(OUT/f'credit_{name}_importance.csv',index=False)
    base=np.repeat(y.iloc[train].mean(),len(test))
    metrics['baseline']={'test_brier':brier_score_loss(y.iloc[test],base),'test_auc':.5}
    selected=min(metrics,key=lambda n:metrics[n].get('cv_brier',float('inf')))
    return {'dataset':'OpenML 31 / German Credit','n':len(y),'train':len(train),'test':len(test),'split':'stratified random; no dates available; not temporal validation','models':metrics,'selected_by_training_cv_brier':selected}

def market():
    import yfinance as yf
    yf.set_tz_cache_location('.cache/yfinance')
    raw=yf.download(['SPY','IEF','GLD'],start='2015-01-01',end='2026-12-14',auto_adjust=True,progress=False)['Close'].dropna()
    raw.to_csv(OUT/'market_prices.csv')
    ret=raw.pct_change().dropna().mean(axis=1) # daily rebalanced equal-weight hypothetical portfolio
    loss=-ret; rows=[]; window=250; confidence=.975
    for i in range(window,len(loss)):
        history=loss.iloc[i-window:i]; var=float(history.quantile(confidence)); es=float(history[history>=var].mean())
        param=float(history.mean()+history.std(ddof=1)*norm.ppf(confidence))
        rows.append((str(loss.index[i].date()),float(loss.iloc[i]),var,es,param))
    df=pd.DataFrame(rows,columns=['date','loss','historical_var','historical_es','normal_var'])
    df.to_csv(OUT/'market_backtest.csv',index=False)
    assert np.all(df.historical_es>=df.historical_var)
    result={'assets':['SPY','IEF','GLD'],'window':window,'confidence':confidence,'observations':len(df),'costs':'excluded','weights':'equal; daily rebalanced'}
    for model in ['historical_var','normal_var']:
        hits=(df.loss>df[model]); result[model]={'exceptions':int(hits.sum()),'exception_rate':float(hits.mean()),'coverage_binomial_pvalue':float(binomtest(int(hits.sum()),len(hits),1-confidence).pvalue)}
    return result

if __name__=='__main__':
    report={'credit':credit(),'market':market()}
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
