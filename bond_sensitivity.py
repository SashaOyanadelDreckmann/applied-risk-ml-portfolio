"""Illustrative fixed-rate bond; annual coupons, flat yield, no credit spread."""
import json,pathlib
import numpy as np

def price(yield_rate,coupon=.04,maturity=5,face=100):
 if yield_rate<=-1 or maturity<1:raise ValueError('invalid yield or maturity')
 t=np.arange(1,maturity+1);cf=np.full(maturity,coupon*face);cf[-1]+=face
 return float(np.sum(cf/(1+yield_rate)**t))

def run():
 y=.05;h=1e-4;p=price(y)
 duration=-(price(y+h)-price(y-h))/(2*h*p)
 convexity=(price(y+h)+price(y-h)-2*p)/(h*h*p)
 scenarios=[]
 for bps in [-200,-100,-50,50,100,200]:
  delta=bps/10000;exact=price(y+delta)/p-1;approx=-duration*delta+.5*convexity*delta**2
  scenarios.append({'shock_bps':bps,'exact_return':exact,'duration_convexity_return':approx,'approximation_error':approx-exact})
 result={'assumptions':{'face':100,'annual_coupon':.04,'maturity_years':5,'flat_yield':y},'price':p,'modified_duration':duration,'convexity':convexity,'scenarios':scenarios}
 pathlib.Path('results/bond_sensitivity.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':print(json.dumps(run(),indent=2))
