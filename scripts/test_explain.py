"""Exercise mixed explanations in independent DuckDB CLI processes."""
import json
import math
import subprocess
import sys
from pathlib import Path

cli, extension = sys.argv[1:3]


def literal(v):
    return "'" + json.dumps(v).replace("'", "''") + "'"


def query(expr, error=None):
    path = str(Path(extension).resolve()).replace("'", "''")
    result = subprocess.run([cli, '-init', '/dev/null', '-unsigned', '-list', '-noheader',
                             '-bail', '-c', f"LOAD '{path}'; SELECT {expr};"],
                            text=True, capture_output=True, timeout=30)
    if error:
        assert result.returncode > 0 and error in result.stderr, result.stderr
        return {}
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


from itertools import permutations
from statistics import mean, stdev


def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8), (name,a,b)


def call(fn, data, error=None):
    return query(f"ml_{fn}({literal(model)},{literal(data)})", error)


def predict(rows):
    return call('predict_mixed', dict(columns=columns,rows=rows))


columns = ['x','g','h']
rows = [[i%11, 'ABC'[i%3], i%7] for i in range(45)]
rows[4][0] = None
rows[8][1] = None
sample = [9,'C',1]
bg = [[1,'A',3],[5,'B',5],[None,None,2],[8,'C',6]]
# Enumerate every raw-feature coalition from normal model predictions.
hybrid = [[sample[j] if mask & (1<<j) else r[j] for j in range(3)]
          for mask in range(8) for r in bg]
reg = [i%11 + (i%3)*3 - (i%7)*.25 for i in range(len(rows))]
binary = ['yes' if v>7 else 'no' for v in reg]
multi = ['abc'[int(v>5)+int(v>10)] for v in reg]
for target, metric, names in [
    (reg,'rmse',['linear_regression','ridge_regression','lasso_regression','elastic_net',
                 'robust','polynomial_regression','decision_tree','random_forest','xgboost_regression']),
    (binary,'brier',['logistic_regression','tree_classifier','rf_classifier','xgboost_binary']),
    (multi,'log_loss',['multilogistic','rf_multiclass','xgboost_multiclass'])]:
    for name in names:
        params = {'lambda':1} if name in ('ridge_regression','polynomial_regression') else {}
        if 'forest' in name or 'rf_' in name or 'xgboost' in name:
            params = {'n_estimators':6,'max_depth':3}
        data = dict(columns=columns,rows=rows,categorical=['g'],numeric_fill='mean',
                    category_fill='mode',standardize=True,target=target,params=params)
        model = query(f"ml_train_mixed('{name}',{literal(data)})")
        im = dict(columns=columns,rows=rows,target=target,metric=metric,repeats=3,seed=42)
        result = call('permutation_importance',im)
        assert result == call('permutation_importance',im)
        assert [v['feature'] for v in result['features']] == columns
        for f in result['features']:
            close(f['importance'],mean(f['deltas']))
            close(f['sd'],stdev(f['deltas']))
        opts = {'class':'b'} if target is multi else {}
        req = dict(columns=columns,row=sample,background=bg,**opts)
        a = call('explain_mixed',req)
        assert a['columns']==columns
        close(a['output'],a['baseline']+sum(a['shap']))
        if a['split_counts'] is not None:
            assert sum(a['split_counts'])>0
        curve = call('partial_dependence',dict(columns=columns,rows=bg,feature='g',
                     grid=['B',None],ice=True,**opts))
        for point in curve['points']:
            pred = predict([[x,point['value'],h] for x,g,h in bg])
            expected = ([r[1] for r in pred['probabilities']] if target is multi else
                        pred.get('positive_probability',pred['predictions']))
            assert point['ice']==expected
            close(point['mean'],mean(expected))
        pred = predict(hybrid)
        vals = pred.get('positive_probability',pred['predictions'])
        if target is multi:
            vals = [v[1] for v in pred['probabilities']]
        close(a['score'],vals[-1])
        base, phi = a['baseline'],a['shap']
        if a['scale']=='logit':
            vals = [math.log(v/(1-v)) for v in vals]
        if a['scale']=='class_logit':
            ref = call('explain_mixed',dict(req,**{'class':'a'}))
            vals = [math.log(v[1]/v[0]) for v in pred['probabilities']]
            base -= ref['baseline']
            phi = [v-w for v,w in zip(phi,ref['shap'])]
        value = [mean(vals[i:i+len(bg)]) for i in range(0,len(vals),len(bg))]
        close(base,value[0])
        oracle = [0.,0.,0.]
        for order in permutations(range(3)):
            mask = 0
            for j in order:
                nxt = mask | (1<<j)
                oracle[j] += (value[nxt]-value[mask])/6
                mask = nxt
        for actual, expected in zip(phi,oracle,strict=True):
            close(actual,expected)
        if a['coefficients']:
            info=a['coefficients']
            raw=info['raw_intercept']
            for entry in info['terms']:
                col,*level=entry['term']
                v=sample[columns.index(col)]
                raw+=entry['raw']*(int(v==level[0]) if level else v)
            close(raw,a['output'])
        if name in ('linear_regression','tree_classifier','multilogistic'):
            for objective in {'linear_regression':['mae','r2'], 'tree_classifier':['roc_auc','f1'],
                              'multilogistic':['accuracy','macro_f1']}[name]:
                call('permutation_importance',dict(im,metric=objective))
        print(name,a['scale'],'oracle passed')
        if name=='xgboost_multiclass':
            call('explain_mixed',dict(req,background=[]),'background rows')
            call('explain_mixed',dict(req,**{'class':'absent'}),'known multiclass')
            call('partial_dependence',dict(columns=columns,rows=bg,feature='g',grid=['absent'],**opts),'unknown category')
            call('partial_dependence',dict(columns=columns,rows=bg,feature='g',grid=['A']*257,**opts),'1..256')
            call('permutation_importance',dict(im,repeats=0),'repeats')
            call('permutation_importance',dict(im,features=['x','x']),'duplicate')
            call('permutation_importance',dict(im,target=['unknown']*len(rows)),'unknown target')
# Known linear model and independent validation rows. The unused column is constant here.
data=dict(columns=['x','h'],rows=[[i,i%3] for i in range(12)],target=[2*i+1 for i in range(12)],
          categorical=[],numeric_fill='mean',category_fill='mode',standardize=True)
model=query(f"ml_train_mixed('linear_regression',{literal(data)})")
val=dict(columns=['h','x'],rows=[[0,i] for i in range(12,18)])
imp=dict(val,seed=12,repeats=8,target=[2*i+1 for i in range(12,18)])
for metric in ['rmse','r2']:
    result=call('permutation_importance',dict(imp,metric=metric))
    assert result['features'][0]['importance']>0
    close(result['features'][1]['importance'],0.)
    print(metric,result['features'][0]['importance'])
curve=call('partial_dependence',dict(val,feature='x',grid=[None,10],ice=True))
close(curve['points'][0]['mean'],12.)
close(curve['points'][1]['mean'],21.)
print('negative cases, coefficient replay and saved imputation passed')
