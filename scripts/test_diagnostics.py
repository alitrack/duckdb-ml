"""Exercise prediction diagnostics in independent DuckDB CLI processes."""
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


def evaluate(kind, data, error=None):
    return query(f"ml_{kind}_eval({literal(data)})", error)


def close(a,b):
    assert math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12), (a,b)


boot = dict(repeats=500, seed=21)
y = [0,1,0,1,0,1,1,0]
p = [0,.3,.3,.5,.5,.8,1,.9]
grid = [.1,.3,.5,.8,.95]
b = dict(target=y, positive_probability=p)
legacy = evaluate('binary', b)
v = evaluate('binary', dict(b, decision_thresholds=grid, bootstrap=boot))
assert v == evaluate('binary', dict(b, decision_thresholds=grid, bootstrap=boot))
assert {k:x for k,x in v.items() if k not in ('bootstrap','decision_curve')} == legacy
assert not {'bootstrap','decision_curve'} & legacy.keys()
for t,point in zip(grid,v['decision_curve'],strict=True):
    assert point['threshold']==t and point['treat_none']==0
    utility = [1 if a else -t/(1-t) for a in y]
    close(point['model'],sum(u for u,s in zip(utility,p) if s>=t)/len(y))
    close(point['treat_all'],sum(utility)/len(y))
    assert point['tp']==sum(a for a,s in zip(y,p) if s>=t)
    assert point['fp']==sum(1-a for a,s in zip(y,p) if s>=t)
for q in v['curve'][1:]:
    mask = [s>=q['threshold'] for s in p]
    tp = sum(a for a,m in zip(y,mask) if m)
    close(q['tpr'],tp/sum(y))
    close(q['fpr'],(sum(mask)-tp)/y.count(0))
    close(q['precision'],tp/sum(mask))
    close(q['recall'],q['tpr'])
close(v['youden']['j'],max(q['tpr']-q['fpr'] for q in v['curve']))
assert sum(q['n'] for q in v['calibration'])==len(y)
assert sum(q['events'] for q in v['calibration'])==sum(y)
for key,interval in v['bootstrap']['intervals'].items():
    assert 0<=interval['low']<v[key]<interval['high']<=1
perfect = evaluate('binary',dict(b,positive_probability=y,bootstrap=boot))
for name,score in [('roc_auc',1),('average_precision',1),('brier',0)]:
    assert perfect['bootstrap']['intervals'][name]==dict(low=score,high=score,constant=True)
for bad in [[],[0],[1],[.1,.1],[.6,.2],[.5]*1001]:
    evaluate('binary',dict(b,decision_thresholds=bad),'decision_thresholds')
evaluate('binary',dict(target=[0,1],positive_probability=[0,1],bootstrap=boot),'two rows per class')
print('Binary curves, decisions, legacy keys, intervals and rejection passed')
reg = dict(target=[2,4,6,8],predictions=[3,4,4,10],bootstrap=boot)
w = evaluate('regression',reg)
assert w==evaluate('regression',reg)
assert w['target']==reg['target'] and w['predictions']==reg['predictions']
assert w['residuals']==[-1,0,2,-2]
close(w['mae'],1.25)
close(w['rmse'],1.5)
close(w['r2'],.55)
for key in ['mae','rmse']:
    ci=w['bootstrap']['intervals'][key]
    assert 0<=ci['low']<w[key]<ci['high']<=2
flat=evaluate('regression',dict(target=[3,3],predictions=[2,4],bootstrap=boot))
assert flat['r2'] is None and flat['bootstrap']['intervals']['mae']['constant']
evaluate('regression',dict(reg,predictions=[1]),'validation rows')
evaluate('regression',dict(reg,bootstrap=dict(boot,repeats=99)),'100..10000')
evaluate('regression',dict(target=[1]*1001,predictions=[0]*1001,
                           bootstrap=dict(boot,repeats=10000)),'sampled rows')
evaluate('regression',dict(reg,target=[1e300,0,0,0]),'non-finite')
print('Regression residuals, intervals and rejection passed')
for algo,kind,field,key,target in [('ridge_regression','regression','predictions','rmse',list(range(24))),
                                  ('tree_classifier','binary','positive_probability','roc_auc',[0,1]*12)]:
    data=dict(columns=['x'],rows=[[i] for i in range(24)],target=target,categorical=[],
              numeric_fill='mean',category_fill='mode',params={'lambda':1} if kind=='regression' else {})
    request=dict(data=data,seed=4,split=dict(method='kfold',k=3))
    run=query(f"ml_resample('{algo}',{literal(request)})")['runs'][0]
    result=evaluate(kind,{'target':target,field:run['scores']})
    close(result[key],run['evaluation'][key])
    print(algo,'OOF replay passed')
