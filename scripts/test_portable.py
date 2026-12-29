"""Exercise every Algorithm entry and replay supported artifacts in fresh CLI processes."""
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

cli, extension = sys.argv[1:]
load = "LOAD '" + str(Path(extension).resolve()).replace("'", "''") + "';"
root = Path(__file__).resolve().parents[1]
source = (root / 'src/model/types.rs').read_text()
algorithms = re.findall(r'Algorithm::\w+ => write!\(f, "(\w+)"\)', source)
external = {'onnx', 'xgboost_classifier', 'xgboost_regressor'}
portable = {'linear_regression', 'ridge_regression', 'lasso_regression', 'elastic_net',
            'robust', 'polynomial_regression', 'logistic_regression', 'pca'}
if len(set(algorithms)) != 34 or len(algorithms) != 34:
    raise ValueError('Update the algorithm audit')


def run(sql, db: str | Path=':memory:', reject=None, readonly=False) -> str:
    r = subprocess.run([cli, '-init', '/dev/null', '-unsigned', '-list', '-noheader',
                        '-bail', *(['-readonly'] if readonly else []), str(db), '-c', load + sql], text=True, capture_output=True, timeout=30)
    if reject:
        if r.returncode <= 0 or reject not in r.stderr:
            raise RuntimeError((reject, r.returncode, r.stderr))
        return ''
    r.check_returncode()
    return r.stdout.strip().splitlines()[-1]


def train(name):
    x = json.dumps([[i/10, (i*i % 7)/5] for i in range(12)])
    y = json.dumps([0]*6 + [1]*6)
    times = json.dumps(list(range(1, 13)))
    options = {'ridge_regression': {'lambda': 1}, 'tsne': {'perplexity': 3, 'max_iters': 10},
               'arima': {'p': 1, 'd': 0, 'q': 0}}
    if name == 'cox':
        return f"SELECT ml_cox_train('m','{times}','{y}','{x}','{{}}');"
    if name == 'kaplan_meier':
        return f"SELECT ml_km_train('m','{times}','{y}');"
    params = json.dumps(options.get(name, {}))
    return f"SELECT ml_train_model('m','{name}','{y}','{x}','{params}');"


with tempfile.TemporaryDirectory() as tmp:
    db = Path(tmp) / 'models.db'
    for name in algorithms:
        sql = train(name)
        if name in external:
            run(sql, reject='cannot be trained' if name == 'onnx' else 'trained outside')
            print(name, 'training rejected')
            continue
        row = '[1]' if name in ('arima', 'kaplan_meier') else '[0.2,0.8]'
        if not math.isfinite(float(run(sql + f"FROM ml_predict('m','{row}');"))):
            raise ValueError(name)
        if name not in portable:
            run(sql + "SELECT ml_export_model('m');", reject='unsupported portable model')
            print(name, 'predict only in this audit')
            continue
        batch = '[[0.2,0.8],[1.7,-1.0]]'
        fn = {'pca': 'ml_pca_output', 'logistic_regression': 'ml_predict_proba'}.get(
            name, 'ml_predict_batch_value')
        old = json.loads(run(sql + "CREATE OR REPLACE TABLE models AS SELECT ml_export_model('m') payload;"
                             + f"SELECT {fn}('m','{batch}');", db))
        new = json.loads(run(f"SELECT ml_predict_saved(payload,'{batch}') FROM models;", db, readonly=True))
        if old != (new if isinstance(old, dict) else new['predictions']):
            raise ValueError((name, old, new))
        if name != 'pca':
            c = json.loads(run(sql + "SELECT ml_coefficients('m');"))
            for i, features in enumerate(json.loads(batch)):
                expanded = [v**k for v in features for k in range(1, c['degree']+1)]
                z = c['intercept'] + sum(a*b for a, b in zip(expanded, c['coefficients'], strict=True))
                if name == 'logistic_regression':
                    z = 1/(1+math.exp(-z))
                    actual = new['positive_probability'][i]
                else:
                    actual = new['predictions'][i]
                if not math.isclose(z, actual, abs_tol=1e-12, rel_tol=1e-12):
                    raise ValueError((name, z, actual))
        print(name, 'replayed')
    run("SELECT ml_predict_saved('{}','[]')", reject='missing field')
    run(train('linear_regression') + "SELECT ml_predict_proba('m','[]')", reject='binary logistic')
    run(train('pca') + "SELECT ml_coefficients('m')", reject='regression model required')
    run(train('pca') + "SELECT ml_export_model('m')", db)
    run("FROM ml_predict('m','[1,2]')", db, reject='not loaded')

# Named artifacts are independent of the live model registry. Compare both
# preprocessing modes with a second process and independently scaled v1 input.


def literal(value):
    return "'" + json.dumps(value, ensure_ascii=False).replace("'", "''") + "'"


with tempfile.TemporaryDirectory() as tmp:
    db = Path(tmp) / 'named.db'
    columns = ['年龄', "patient's weight"]
    rows = [[i+25, 53 + (i*i % 7)] for i in range(12)]
    probe = [[42, 67], [33, 45]]
    ordered = literal(dict(columns=columns, rows=probe))
    shuffled = literal(dict(columns=columns[::-1], rows=[r[::-1] for r in probe]))
    for name in sorted(portable):
        for scale in (False, True):
            target = [] if name == 'pca' else [0]*6+[1]*6
            if name == 'logistic_regression':
                target = ['无']*6 + ['有']*6
            params = {'lambda': 1} if name == 'ridge_regression' else {}
            data = dict(columns=columns, rows=rows, target=target, params=params, standardize=scale)
            first = run(f"CREATE OR REPLACE TABLE artifacts AS SELECT ml_train_named('{name}',"
                        f"{literal(data)}) AS a; SELECT ml_predict_named(a,{ordered}) FROM artifacts;", db)
            again = run(f"SELECT ml_predict_named(a,{shuffled}) FROM artifacts;", db, readonly=True)
            if first != again:
                raise ValueError((name, scale, first, again))
            if scale:
                obj = json.loads(run('SELECT a FROM artifacts;', db, readonly=True))
                means = [statistics.mean(c) for c in zip(*rows)]
                sds = [statistics.stdev(c) for c in zip(*rows)]
                for field, expected in [('mean', means), ('sd', sds)]:
                    for actual, ref in zip(obj['preprocessing'][field], expected, strict=True):
                        if not math.isclose(actual, ref, rel_tol=1e-12):
                            raise ValueError((name, field, actual, ref))
                # Use the verified stored floats to avoid platform-dependent rounding.
                prep = obj['preprocessing']
                scaled = [[(v-prep['mean'][j])/prep['sd'][j] for j, v in enumerate(r)] for r in probe]
                inner = literal(dict(version=1, model=obj['model']))
                if run(f"SELECT ml_predict_saved({inner},{literal(scaled)});") != again:
                    raise ValueError((name, 'incorrect scaling'))
            print(name, 'named replay', scale)
    for bad, reason in [(['年龄'], 'missing feature'), (columns+['new'], 'extra feature'),
                        (['年龄']*2, 'duplicate feature'), (['AGE', columns[1]], 'missing feature')]:
        batch = literal(dict(columns=bad, rows=[[0]*len(bad)]))
        run(f"SELECT ml_predict_named(a,{batch}) FROM artifacts;", db, reason, readonly=True)
    obj = json.loads(run('SELECT a FROM artifacts;', db, readonly=True))
    obj['preprocessing'].pop('sd')
    run(f"SELECT ml_predict_named({literal(obj)},{ordered});", reject='missing field')
    run(f"SELECT ml_predict_named(a,'[[42,67]]') FROM artifacts;", db, 'invalid type', readonly=True)
    # Independent target in raw units: y = 2*age + 3*weight - 4.
    data = dict(columns=columns, rows=rows, standardize=True,
                target=[2*x + 3*y - 4 for x, y in rows])
    values = run(f"SELECT ml_predict_named(ml_train_named('linear_regression',"
                 f"{literal(data)}),{shuffled});")
    for (x, y), actual in zip(probe, json.loads(values)['predictions'], strict=True):
        if not math.isclose(actual, 2*x + 3*y - 4, abs_tol=1e-10, rel_tol=0):
            raise ValueError(('raw units', x, y, actual))


# A fresh read-only process scores raw, reordered rows. Compare with an
# independently encoded numeric training set, including string "null" vs null.
with tempfile.TemporaryDirectory() as tmp:
    db = Path(tmp) / 'mixed.db'
    columns = ['收入', "city's name"]
    raw = [[x, g] for x, g in zip([1, 2, 3, 4, None, 6, 7, 8, 12, 15, 16, 90],
                                   ['B', 'A', 'null', None] * 3, strict=True)]
    query = [[None, None], ['B', 13], ['null', 3], ['A', None]]
    batch = literal(dict(columns=columns[::-1], rows=query))
    for method, category in [('median', 'mode'), ('mean', 'separate')]:
        fill = getattr(statistics, method)(x for x, _ in raw if x is not None)

        def encode(x, g):
            return [fill if x is None else x, int(g == 'B'), int(g == 'null')] + (
                [int(g is None)] if category == 'separate' else [])

        encoded = [encode(x, g) for x, g in raw]
        numeric = [str(i) for i in range(len(encoded[0]))]
        reference = literal(dict(columns=numeric, rows=[encode(x, g) for g, x in query]))
        for name in sorted(portable):
            target = [] if name == 'pca' else [0]*6 + [1]*6
            if name == 'logistic_regression':
                target = ['否']*6 + ['是']*6
            params = {'lambda': 1} if name in ('ridge_regression', 'polynomial_regression') else {}
            options = dict(standardize=True, params=params, target=target)
            data = dict(columns=columns, categorical=columns[1:], rows=raw,
                        numeric_fill=method, category_fill=category, **options)
            manual = dict(columns=numeric, rows=encoded, **options)
            expected = run(f"SELECT ml_predict_named(ml_train_named('{name}',"
                           f"{literal(manual)}),{reference});")
            run(f"CREATE OR REPLACE TABLE fitted AS SELECT ml_train_mixed('{name}',"
                f"{literal(data)}) m; SELECT count(*) FROM fitted;", db)
            actual = run(f"SELECT ml_predict_mixed(m,{batch}) FROM fitted;", db, readonly=True)
            if json.loads(actual) != json.loads(expected):
                raise ValueError((name, method, actual, expected))
            print(name, 'mixed', method, category)
    unseen = literal(dict(columns=columns, rows=[[None, 'new']]))
    run(f"SELECT ml_predict_mixed(m,{unseen}) FROM fitted;", db, 'unknown category', readonly=True)
    fallback = dict(data, unknown='baseline')
    baseline = literal(dict(columns=columns, rows=[[None, 'A']]))
    same = run(f"WITH t AS (SELECT ml_train_mixed('robust',{literal(fallback)}) m) "
               f"SELECT ml_predict_mixed(m,{unseen}) = ml_predict_mixed(m,{baseline}) FROM t;")
    if same != 'true':
        raise ValueError('baseline fallback')
    obj = json.loads(run('SELECT m FROM fitted;', db, readonly=True))
    obj['rules'][1]['levels'].reverse()
    run(f"SELECT ml_predict_mixed({literal(obj)},{batch});", reject='invalid levels')
    for bad, reason in [([[None, 'A']], 'all missing'), ([[1, 'A']], 'constant category'),
                        ([[1, 1]], 'expected string'), ([['1', 'A']], 'expected number'),
                        ([[1]], 'invalid training rows'),
                        ([[i, str(i)] for i in range(1026)], 'exceeds 1024')]:
        run(f"SELECT ml_train_mixed('robust',{literal(dict(data, rows=bad))});", reject=reason)
    clean = dict(data, rows=[[1, 'B'], [3, 'A'], [5, 'A'], [8, 'B']], target=[1, 3, 5, 8])
    fit = f"ml_train_mixed('linear_regression',{literal(clean)})"
    run(f"SELECT ml_predict_mixed({fit},{batch});", reject='unknown category')
    corrupt = json.loads(run(f"SELECT {fit};"))
    corrupt['inner']['columns'].reverse()
    run(f"SELECT ml_predict_mixed({literal(corrupt)},{baseline});", reject='inconsistent encoded')
    run(f"SELECT ml_train_mixed('polynomial_regression',{literal(clean)});", reject='positive lambda')
