"""Exercise every Algorithm entry and replay supported artifacts in fresh CLI processes."""
import json
import math
import re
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
