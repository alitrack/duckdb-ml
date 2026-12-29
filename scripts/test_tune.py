"""Exercise ml_tune in independent DuckDB CLI processes."""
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


def tune(req, error=None):
    return query(f'ml_tune({literal(req)})', error)


def grid(algorithm, **params):
    return dict(algorithm=algorithm, grid=params)


def close(x, y):
    assert math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-10), (x, y)


x = [[None if i == 7 else i] for i in range(30)]
y = [i * 2 + (i % 5) for i in range(30)]
data = dict(columns=['x'], rows=x, target=y, categorical=[], numeric_fill='mean',
            category_fill='mode', standardize=True)
configs = [grid('ridge_regression', **{'lambda': [.1, 1, 10]}),
           grid('decision_tree', max_depth=[1, 3], min_samples_leaf=[1, 2])]
base = dict(seed=42, k=3, outer_k=3, data=data, candidates=configs, metric='rmse')
r = tune(base)
assert r['grid_size'] == len(r['leaderboard']) == 7 and r['fits'] == 88
assert r['best'] == r['leaderboard'][0] and r['direction'] == 'minimize'
print('best', r['best'], 'nested', r['nested']['runs'][0]['evaluation'])
ids = None
for row in r['leaderboard']:
    req = dict(seed=42, split=dict(method='kfold', k=3), data=dict(data, params=row['params']))
    result = query(f"ml_resample('{row['algorithm']}',{literal(req)})")['runs'][0]
    if ids is None:
        ids = result['fold_id']
    assert ids == result['fold_id']
    close(row['score'], math.sqrt(sum((a-b)**2 for a,b in zip(y, result['scores'])) / len(y)))

# Rebuild every inner selection from the outer training rows only.
outer = r['nested']['runs'][0]
for fold in outer['folds']:
    train = [i for i,f in enumerate(outer['fold_id']) if f != fold['fold']]
    test = sorted(set(range(len(y))) - set(train))
    inner = dict(data, rows=[x[i] for i in train], target=[y[i] for i in train])
    sel = tune(dict(base, data=inner, seed=fold['inner_seed'], outer_k=None))
    assert sel['best'] == fold['inner_best']
    batch = dict(columns=['x'], rows=[x[i] for i in test])
    replay = query(f"ml_predict_mixed({literal(sel['model'])},{literal(batch)})")
    for i, v in zip(test, replay['predictions'], strict=True):
        close(outer['scores'][i], v)

changed = dict(data, target=[v+1000 if f == 0 else v for v,f in zip(y, outer['fold_id'])])
other = tune(dict(base, data=changed))['nested']['runs'][0]
assert other['folds'][0]['inner_best'] == outer['folds'][0]['inner_best']
assert other['evaluation']['rmse'] != outer['evaluation']['rmse']
for i, f in enumerate(outer['fold_id']):
    if f == 0:
        close(outer['scores'][i], other['scores'][i])

# Replay the full-data winner in a new process.
best = r['best']
full = dict(data, params=best['params'])
assert query(f"ml_train_mixed('{best['algorithm']}',{literal(full)})") == r['model']
sample = dict(base, random_trials=3)
selected = tune(sample)
assert selected == tune(sample) and len(selected['leaderboard']) == 3
assert len({literal(v) for v in selected['leaderboard']}) == 3
assert selected['leaderboard'] != tune(dict(sample, seed=98))['leaderboard']

for labels, models, objectives in [
    (y, configs, ['rmse','mae','r2']),
    (['a','z']*15, [grid('rf_classifier', n_estimators=[5, 9]), grid('tree_classifier')],
     ['roc_auc','brier','f1']),
    (['c','a','b']*10, [grid('multilogistic'), grid('rf_multiclass', n_estimators=[5, 9]),
                        grid('xgboost_multiclass', n_estimators=[3])], ['accuracy','macro_f1','log_loss'])]:
    for metric in objectives:
        req = dict(base, data=dict(data,target=labels), metric=metric, candidates=models)
        res = tune(req)
        scores = [v['score'] for v in res['leaderboard']]
        maximize = metric in ['r2','roc_auc','f1','accuracy','macro_f1']
        assert scores == sorted(scores, reverse=maximize)
        assert res == tune(req)
        print(metric, scores)

for patch, error in [({'candidates': []}, 'empty candidate'),
                     ({'candidates':[grid('pca')]}, 'supervised models'),
                     ({'metric':'roc_auc'}, 'incompatible metric'),
                     ({'random_trials':8}, 'outside grid'),
                     ({'outer_k':30}, '500 fits'),
                     ({'data':dict(data,target=[1]*30), 'metric':'r2'}, 'undefined objective'),
                     ({'candidates':[grid('decision_tree', max_depth=[2,2])]}, 'duplicate'),
                     ({'candidates':[grid('decision_tree', max_depth=[1,0])], 'random_trials':1}, 'invalid parameter'),
                     ({'candidates':[grid('decision_tree', max_depth=[])]}, 'empty axis'),
                     ({'candidates':[grid('decision_tree', max_depth=[1]*1025)]}, '1024'),
                     ({'candidates':[grid('ridge_regression')]}, 'positive lambda')]:
    tune(dict(base, **patch), error)
print('Grid, random, nested isolation, model replay and rejection tests passed')
# Smoke-test all supported families in nested comparisons.
for metric, labels, names in [
    ('mae', y, ['linear_regression', 'ridge_regression', 'lasso_regression', 'elastic_net',
                'robust', 'polynomial_regression', 'decision_tree', 'random_forest', 'xgboost_regression']),
    ('brier', [0,1]*15, ['logistic_regression', 'rf_classifier', 'tree_classifier', 'xgboost_binary']),
    ('log_loss', ['z','a','m']*10, ['multilogistic', 'rf_multiclass', 'xgboost_multiclass'])]:
    options = [configs[0] if name == 'ridge_regression' else grid(name) for name in names]
    run = tune(dict(base, candidates=options, metric=metric, data=dict(data, target=labels)))
    assert {v['algorithm'] for v in run['leaderboard']} == set(names)
    print(metric, len(names), 'models passed')
