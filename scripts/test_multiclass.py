"""Run as python3 scripts/test_multiclass.py CLI EXTENSION [--sklearn]."""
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


def evaluate(c, y, p, error=None):
    arg = literal(dict(classes=c, target=y, probabilities=p))
    return query(f'ml_multiclass_eval({arg})', error)


classes = ['z', 'a', 'm']
y = ['a', 'm', 'z', 'a', 'a', 'm']
p = [[.5, .5, 0], [.1, .8, .1], [1, 0, 0], [.2, .7, .1], [.1, .9, 0], [.5, .5, 0]]
r = evaluate(classes, y, p)
assert r['confusion_matrix'] == [[1, 0, 0], [1, 2, 0], [1, 1, 0]]
assert r['per_class'][2]['precision'] == 0 and r['clipped'] == 1
assert evaluate(classes, y, [row[::-1] for row in p])['confusion_matrix'] != r['confusion_matrix']
assert evaluate(classes, ['z'], [[1, 0, 0]])['macro_ovr_auc'] is None
for bad in ([0, 1], [0, .1, .1], [-1, 1, 1]):
    evaluate(classes, ['a'], [bad], 'invalid probability')
evaluate(classes, ['b'], [[1, 0, 0]], 'unknown target')
evaluate(['a'] * 3, y, p, 'invalid classes')

if '--sklearn' in sys.argv:
    from sklearn import metrics as m
    import numpy as np
    truth = [classes.index(v) for v in y]
    pred = np.argmax(p, axis=1)
    np.testing.assert_array_equal(r['confusion_matrix'], m.confusion_matrix(truth, pred))
    for avg in ['macro', 'micro', 'weighted', None]:
        for key, expected in zip(['precision', 'recall', 'f1'], m.precision_recall_fscore_support(
                truth, pred, average=avg, zero_division=0)):
            actual = r[avg][key] if avg else [v[key] for v in r['per_class']]
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    for key, expected in [('kappa', m.cohen_kappa_score(truth, pred)),
                          ('log_loss', m.log_loss(truth, p)),
                          ('macro_ovr_auc', m.roc_auc_score(truth, p, multi_class='ovr'))]:
        assert math.isclose(r[key], expected, abs_tol=1e-12, rel_tol=1e-12)
    print('sklearn reference passed', r['kappa'], r['log_loss'], r['macro_ovr_auc'])

for name in ['multilogistic', 'rf_multiclass', 'xgboost_multiclass']:
    labels = [91, -7, 8] if name == 'rf_multiclass' else classes
    target = labels * 10
    batch = dict(columns=['x'], rows=[[-3], [0], [3]] * 10)
    data = dict(batch, target=target, categorical=[], numeric_fill='mean', category_fill='mode',
                params={} if name == 'multilogistic' else {'n_estimators': 12})
    model = query(f"ml_train_mixed('{name}',{literal(data)})")
    sql = f'ml_predict_mixed({literal(model)},{literal(batch)})'
    out = query(sql)
    assert query(sql) == out and out['classes'] == sorted(labels)
    assert out['predictions'] == target, name
    for label, row in zip(target, out['probabilities']):
        assert math.isclose(sum(row), 1) and row.index(max(row)) == sorted(labels).index(label)
    model['inner']['model']['classifier']['classes'].reverse()
    query(f'ml_predict_mixed({literal(model)},{literal(batch)})', 'invalid multiclass model')
    for split in [dict(method='kfold', k=3), dict(method='holdout', test_fraction=.3)]:
        request = dict(data=data, split=split, seed=42, repeats=2)
        expr = f"ml_resample('{name}',{literal(request)})"
        result = query(expr)
        assert result == query(expr) and result['classes'] == sorted(labels)
        for run in result['runs']:
            for fold in run['folds']:
                counts = [v['support'] for v in fold['evaluation']['per_class']]
                assert min(counts) >= 3 and max(counts) <= 4
            ids = [i for i, f in enumerate(run['fold_id']) if f is not None]
            assert len(ids) == (30 if 'k' in split else 9)
            assert run['evaluation'] == evaluate(sorted(labels), [target[i] for i in ids],
                                                 [run['scores'][i] for i in ids])
    boundary = dict(request, split=dict(method='kfold', k=10), repeats=1)
    exact = query(f"ml_resample('{name}',{literal(boundary)})")
    assert all(v['support'] == 1 for f in exact['runs'][0]['folds']
               for v in f['evaluation']['per_class'])
    binary = dict(data, target=[0, 1] * 15)
    query(f"ml_train_mixed('{name}',{literal(binary)})", '3..256 classes')
    request['split'] = dict(method='kfold', k=11)
    query(f"ml_resample('{name}',{literal(request)})", 'at least k')
    print(name, 'replay, stratification, repeated K-fold and holdout passed')
