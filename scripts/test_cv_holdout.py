"""Linux SQL acceptance for CV holdout semantics; run on built extension."""
import argparse,json,sys
from pathlib import Path
import duckdb
import numpy as np
from sklearn.linear_model import LinearRegression
p=argparse.ArgumentParser();p.add_argument('--extension',required=True);p.add_argument('--output',required=True);a=p.parse_args()
c=duckdb.connect(config={'allow_unsigned_extensions':'true'});c.execute('LOAD '+"'"+a.extension.replace("'","''")+"'")
checks={}
def cv(algo,x,y,k='2',params=None):
 return json.loads(c.execute('select ml_cross_validate(?,?,?,?,?)',[algo,json.dumps(x),json.dumps(y),json.dumps(params or {}),str(k)]).fetchone()[0])
def test(name,fn):
 try:fn();checks[name]={'pass':True}
 except Exception as e:checks[name]={'pass':False,'error':str(e)}
 print(name,checks[name],flush=True)
def eq(a,b,tol=1e-8):assert abs(a-b)<=tol,(a,b)
x=[[float(i)]for i in range(8)];y=[float(i%2*20)for i in range(8)]
def parity(algo):
 r=cv(algo,x,y,params={'k':1} if algo=='knn_regressor' else None);assert len(r['folds'])==2
 for f in r['folds']:eq(f['mse'],400.0);assert f['r2']is None
 eq(r['mean_mse'],400.0);assert r['mean_r2']is None
for algo in ['linear_regression','decision_tree','random_forest','knn_regressor']:
 test('holdout_'+algo,lambda algo=algo:parity(algo))
def unequal():
 xx=np.arange(7,dtype=float).reshape(-1,1);yy=xx[:,0]**2+np.array([0,1,-2,1,0,-1,2]);r=cv('linear_regression',xx.tolist(),yy.tolist(),3);expected=[]
 for f,row in enumerate(r['folds']):
  mask=np.arange(7)%3==f;m=LinearRegression().fit(xx[~mask],yy[~mask]);pred=m.predict(xx[mask]);mse=float(np.mean((yy[mask]-pred)**2));ss=float(np.sum((yy[mask]-yy[mask].mean())**2));r2=1-float(np.sum((yy[mask]-pred)**2))/ss;eq(row['mse'],mse);eq(row['r2'],r2);expected.append(mse)
 eq(r['mean_mse'],sum(expected)/3)
test('unequal_folds_sklearn',unequal)
def polynomial():
 xx=np.linspace(-1,1,15).reshape(-1,1);yy=3*xx[:,0]**3-2*xx[:,0]+1;r=cv('polynomial_regression',xx.tolist(),yy.tolist(),3,{'degree':3});eq(r['mean_mse'],0.0)
test('polynomial_degree_three',polynomial)
def loo():
 r=cv('linear_regression',[[0.],[1.],[2.],[3.]],[1.,3.,5.,7.],4);eq(r['mean_mse'],0);assert r['mean_r2']is None and all(f['r2']is None for f in r['folds'])
test('leave_one_out_r2_null',loo)
def mixed_r2():
 r=cv('linear_regression',[[float(i)]for i in range(6)],[0.,1.,0.,2.,0.,3.],2)
 assert r['folds'][0]['r2']is None;eq(r['mean_r2'],r['folds'][1]['r2'])
test('r2_own_denominator',mixed_r2)
def no_registry():
 c.execute("select * from ml_train('cv_existing','linear_regression','[1,3,5,7]','[[0],[1],[2],[3]]','{}')").fetchall()
 before=c.execute('select name from ml_list_models()order by name').fetchall();pred=c.execute("select ml_predict_batch_value('cv_existing','[[4]]')").fetchone()[0]
 cv('linear_regression',x,y)
 assert c.execute('select name from ml_list_models()order by name').fetchall()==before
 assert c.execute("select ml_predict_batch_value('cv_existing','[[4]]')").fetchone()[0]==pred
test('registry_unchanged',no_registry)
def batch():
 rows=c.execute("select k,ml_cross_validate('linear_regression',?,?,'{}',k)from(values('2'),('3'))t(k)order by k",[json.dumps(x),json.dumps(y)]).fetchall()
 for k,r in rows:assert json.loads(r)['k']==int(k)
test('per_row_fold_argument',batch)
def rejected(algo,xx,yy,k='2'):
 try:cv(algo,xx,yy,k)
 except duckdb.Error:return
 raise AssertionError('expected explicit SQL error')
for algo in ['logistic_regression','kmeans','arima','cox','pca']:
 test('reject_'+algo,lambda algo=algo:rejected(algo,x,y))
for k in ['abc','2.5','nan','-2','0','1','9']:
 test('reject_k_'+k,lambda k=k:rejected('linear_regression',x,y,k))
test('reject_ragged',lambda:rejected('linear_regression',[[0.],[1.,2.],[2.],[3.]],[0.,1.,2.,3.]))
test('reject_zero_features',lambda:rejected('linear_regression',[[],[],[],[]],[0.,1.,2.,3.]))
result={'duckdb':duckdb.__version__,'extension':a.extension,'checks':checks,'passed':sum(v['pass']for v in checks.values()),'total':len(checks)}
Path(a.output).write_text(json.dumps(result,indent=2));print('RESULT',result['passed'],result['total']);sys.exit(0 if result['passed']==result['total']else 1)
