"""Exercise every Algorithm entry and replay supported artifacts in fresh CLI processes."""
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

cli, extension = sys.argv[1:]
load = "LOAD '" + str(Path(extension).resolve()).replace("'", "''") + "';"
root = Path(__file__).resolve().parents[1]
source = (root / 'src/model/types.rs').read_text()
algorithms = re.findall(r'Algorithm::\w+ => write!\(f, "(\w+)"\)', source)
external = {'onnx', 'xgboost_classifier', 'xgboost_regressor'}
portable = {'linear_regression', 'ridge_regression', 'lasso_regression', 'elastic_net',
            'robust', 'polynomial_regression', 'logistic_regression', 'pca'}
trees = {'decision_tree', 'tree_classifier', 'random_forest', 'rf_classifier',
         'xgboost_regression', 'xgboost_binary'}
binary_trees = {'tree_classifier', 'rf_classifier', 'xgboost_binary'}
portable.update(trees)
if len(set(algorithms)) != 35 or len(algorithms) != 35:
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
        if name in trees:
            key = 'positive_probability' if name == 'xgboost_binary' else 'predictions'
            if old != new[key]:
                raise ValueError((name, old, new))
            run(sql + "SELECT ml_coefficients('m');", reject='regression model required')
            print(name, 'native replay')
            continue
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
            if name in binary_trees | {'logistic_regression'}:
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
            if name in binary_trees | {'logistic_regression'}:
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
            # Forests bootstrap independently. Replay the very same fitted inner artifact.
            if name in ('random_forest', 'rf_classifier'):
                inner = json.loads(run('SELECT m FROM fitted;', db, readonly=True))['inner']
                inner['columns'] = numeric
                expected = run(f"SELECT ml_predict_named({literal(inner)},{reference});")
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


# Base R reference after median and mode fill. In R run lm(y ~ x + g)
# with x=c(1,2,3,4,4,6,7,8), g=factor(c('B','A','A','B','A','A','B','A')).
# Compare cbind(coef(summary(m)),confint(m)), fit statistics, diag(solve(
# cor(model.matrix(m)[,-1]))), fitted(m) and residuals(m), in that order.
ols_input: dict[str, Any] = dict(columns=['x', 'g'], categorical=['g'], numeric_fill='median', category_fill='mode',
                 rows=[[1, 'B'], [2, 'A'], [3, None], [4, 'B'], [None, 'A'], [6, 'A'], [7, 'B'], [8, 'A']],
                 target=[3, 1, 2, 6, 5, 7, 8, 11])
report = json.loads(run(f"SELECT ml_ols_summary({literal(ols_input)});"))
terms = report['coefficients']
if ([t['term'] for t in terms] != [[], ['x'], ['g', 'B']] or terms[0]['vif'] is not None
        or [report[k] for k in ('n', 'df_model', 'df_residual', 'missing_cells')] != [8, 2, 5, 2]):
    raise ValueError(report)
values = [t[k] for t in terms for k in ('estimate', 'std_error', 't_statistic', 'p_value',
                                        'conf_low', 'conf_high')]
values += [report[k] for k in ('r_squared', 'adj_r_squared', 'sigma', 'f_statistic', 'f_p_value')]
values += [t['vif'] for t in terms[1:]] + report['fitted'] + report['residuals']
r_reference = [
    -0.7621359223300975, 1.0853591684140151, -0.7021969726793493, 0.5138899757744378,
    -3.5521404857964995, 2.0278686411363047, 1.296116504854369, 0.20017038018671485,
    6.475066409152933, 0.001309316985899333, 0.7815621615139847, 1.8106708481947533,
    1.2443365695792874, 0.9459683105993029, 1.3154104166459426, 0.24545995123376943,
    -1.1873523867348514, 3.6760255258934262, 0.8940090490215941, 0.8516126686302317,
    1.2848381460280016, 21.08691923152324, 0.003657395885126629, 1.016383495145631,
    1.016383495145631, 1.7783171521035608, 1.8300970873786406, 3.12621359223301,
    5.666666666666666, 4.422330097087379, 7.014563106796117, 9.555016181229773,
    9.606796116504855, 1.2216828478964392, -0.8300970873786406, -1.1262135922330099,
    0.3333333333333342, 0.5776699029126213, -0.014563106796116887, -1.5550161812297727,
    1.3932038834951452,
]
for idx, (actual, ref) in enumerate(zip(values, r_reference, strict=True)):
    if not math.isclose(actual, ref, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError((idx, actual, ref))

simple = dict(columns=['x'], rows=[[i] for i in range(5)], target=[0, 1, 2, 3, 4.00000001])
tail_fit = json.loads(run(f"SELECT ml_ols_summary({literal(simple)});"))
if not (0 < tail_fit['f_p_value'] < 1e-20 and math.isclose(
        tail_fit['f_p_value'], tail_fit['coefficients'][1]['p_value'], rel_tol=1e-6)):
    raise ValueError(tail_fit)
for invalid, reason in [
    (dict(simple, rows=[[1]]*5), 'constant'),
    (dict(simple, target=[1]*5), 'constant'),
    (dict(simple, target=[1, 2, 3, 4, 5]), 'perfect'),
    (dict(simple, target=[1, 2]), 'target length'),
    (dict(simple, rows=[[1], [2]], target=[5, 6]), 'degrees of freedom'),
    (dict(simple, columns=['x', 'z'], rows=[[i, i+1e-10*(i%2)] for i in range(5)]), 'rank deficient'),
    (dict(ols_input, numeric_fill=None), 'explicit fill'),
    (dict(ols_input, category_fill=None), 'explicit fill'),
    (dict(simple, standardize=True), 'unknown field'),
]:
    run(f"SELECT ml_ols_summary({literal(invalid)});", reject=reason)
print('ols reference and rejection tests passed')


# R glm(y ~ x + g, family=binomial(), control=glm.control(epsilon=1e-14)).
# Fill x with median 2 and g with mode A. Recompute the covariance at the final
# probabilities using solve(crossprod(X, (p*(1-p))*X)), then use qnorm(.975).
logit_input: dict[str, Any] = dict(columns=['x', 'g'], categorical=['g'], numeric_fill='median', category_fill='mode',
                   rows=[[i % 5 if i != 7 else None, None if i == 11 else 'AB'[i % 2]]
                         for i in range(20)],
                   target=[0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1])
logit = json.loads(run(f"SELECT ml_logit_summary({literal(logit_input)});"))
if (not logit['converged'] or logit['events'] != 10 or logit['missing_cells'] != 2
        or logit['df_model'] != 2 or logit['df_residual'] != 17
        or [c['term'] for c in logit['coefficients']] != [[], ['x'], ['g', 'B']]):
    raise ValueError(logit)
fields = ('estimate', 'std_error', 'z_statistic', 'p_value', 'wald_chi2', 'conf_low',
          'conf_high', 'odds_ratio', 'or_low', 'or_high')
metrics = ('log_likelihood', 'null_log_likelihood', 'deviance', 'null_deviance', 'aic', 'bic',
           'mcfadden_r_squared', 'lr_chi2', 'lr_p_value')
values = [c[k] for c in logit['coefficients'] for k in fields]
values += [logit[k] for k in metrics] + logit['fitted']
reference = [
    -1.1250250550349212, 0.9605890737858785, -1.1711824397512318, 0.24152545217373272,
    1.3716683071816478, -3.0077450435979314, 0.7576949335280889, 0.324644333281343,
    0.049402954761165255, 2.13335302799613, 0.7128851757361825, 0.39304904695317977,
    1.8137308340073441, 0.06971917556471484, 3.289619538228976, -0.05747680044984238,
    1.4832471519222072, 2.0398681547360824, 0.9441437938436473, 4.407233427618625,
    -0.6754075065875805, 1.0298630983758543, -0.6558226114254719, 0.5119382660143709,
    0.43010329765692557, -2.693902088411085, 1.3430870752359239, 0.5089489782819705,
    0.06761657806094579, 3.8308513965434234, -11.737750125898511, -13.862943611198906,
    23.475500251797023, 27.725887222397812, 29.475500251797023, 32.462697072458994,
    0.15330030510862058, 4.25038697060079, 0.11940986197841313, 0.24508037752077208,
    0.25208040290994527, 0.5746247006041583, 0.5837587955534166, 0.8489661906089526,
    0.14179841761656342, 0.39839912940232725, 0.4074149494254695, 0.7337300371626249,
    0.7409876359495775, 0.24508037752077208, 0.39839912940232725, 0.5746247006041583,
    0.5837587955534166, 0.8489661906089526, 0.14179841761656342, 0.39839912940232725,
    0.4074149494254695, 0.7337300371626249, 0.7409876359495775,
]
for idx, (actual, ref) in enumerate(zip(values, reference, strict=True)):
    if not math.isclose(actual, ref, rel_tol=1e-9, abs_tol=2e-11):
        raise ValueError((idx, actual, ref))

# Exact separation, tied boundary, and separation involving multiple columns.
binary = dict(columns=['x'], rows=[[-2], [-1], [1], [2]], target=[0, 0, 1, 1])
for invalid, reason in [
    (binary, 'separation'),
    (dict(binary, rows=[[-2], [0], [0], [2]]), 'separation'),
    (dict(columns=['a', 'b'], rows=[[-1, 0], [0, -1], [1, -1], [-1, 1], [0, 1], [1, 0]],
          target=[0, 0, 0, 1, 1, 1]), 'separation'),
    (dict(binary, target=[0, 0, 0, 0]), 'numeric 0 and 1'),
    (dict(binary, target=[0, 1, 2, 0]), 'numeric 0 and 1'),
    (dict(binary, target=[0, 1, 0, 1], columns=['x', 'z'],
          rows=[[i, 2*i] for i in range(4)]), 'rank deficient'),
    (dict(logit_input, category_fill=None), 'explicit fill'),
]:
    run(f"SELECT ml_logit_summary({literal(invalid)});", reject=reason)

# Large overlapping sample previously stalled at the line search. Verify the
# intercept score from the returned probabilities, not just the status flag.
large = json.loads(run("""SELECT ml_logit_summary(to_json({'columns':['x'],
    'rows':list([i%5] ORDER BY i), 'target':list(if((i%5)>(i%7),1,0) ORDER BY i)}))
    FROM range(50000)t(i);"""))
if len(large['fitted']) != 50000 or abs(math.fsum(large['fitted']) - large['events']) > 1e-6:
    raise ValueError('large logistic score')
print('logit inference and rejection tests passed')


# Persist one solver result, then open the database read-only in fresh processes.
# These references already passed the independent R checks above.
with tempfile.TemporaryDirectory() as tmp:
    db = Path(tmp) / 'fit.db'
    for algo, request, expected_report, field in [
        ('linear_regression', ols_input, report, 'predictions'),
        ('logistic_regression', logit_input, logit, 'positive_probability'),
    ]:
        bundle = json.loads(run(f"CREATE OR REPLACE TABLE fits AS SELECT ml_fit_summary("
                                f"'{algo}',{literal(request)}) result; SELECT result FROM fits;", db))
        artifact = bundle['artifact']
        inner = artifact['inner']
        model = inner['model']
        coefficients = expected_report['coefficients']
        if (bundle['report'] != expected_report or artifact['version'] != 3
                or model['algorithm'] != algo or artifact['rules'] != expected_report['rules']
                or [model['intercept'], *model['coefficients']] != [c['estimate'] for c in coefficients]
                or [json.loads(t) for t in inner['columns']] != [c['term'] for c in coefficients[1:]]):
            raise ValueError(('fit mismatch', algo))
        reordered = dict(columns=request['columns'][::-1], rows=[r[::-1] for r in request['rows']])
        scored = json.loads(run(f"SELECT ml_predict_mixed(result->'artifact',{literal(reordered)}) "
                                "FROM fits;", db, readonly=True))
        for got, want in zip(scored[field], expected_report['fitted'], strict=True):
            if not math.isclose(got, want, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError((algo, got, want))
        # New observations use the exact reported raw coefficients, with A as baseline.
        new_rows = literal(dict(columns=['g', 'x'], rows=[['B', 3.5], ['A', 2.5]]))
        new = json.loads(run(f"SELECT ml_predict_mixed({literal(artifact)},{new_rows});"))
        b0, b1, b2 = [c['estimate'] for c in coefficients]
        for got, eta in zip(new[field], [b0+3.5*b1+b2, b0+2.5*b1], strict=True):
            want = eta if field == 'predictions' else 1/(1+math.exp(-eta))
            if not math.isclose(got, want, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError((algo, got, want))
        if field == 'positive_probability' and (scored['classes'] != [0, 1] or
                scored['predictions'] != [int(p >= 0.5) for p in expected_report['fitted']]):
            raise ValueError('wrong positive class')
        unseen = literal(dict(columns=['x', 'g'], rows=[[1, 'unseen']]))
        run(f"SELECT ml_predict_mixed(result->'artifact',{unseen}) FROM fits;", db,
            'unknown category', readonly=True)
        print(algo, 'single fit replay passed')

# Failure to fit or reproduce the result must not publish unstable weights.
offset = dict(columns=['x'], rows=[[10**12+i] for i in range(1, 6)], target=[2, 5, 5, 8, 11])
for algo, invalid, reason in [
    ('linear_regression', offset, 'unstable model replay'),
    ('logistic_regression', binary, 'separation'),
    ('logistic_regression', dict(binary, rows=[[-2], [0], [0], [2]]), 'separation'),
    ('linear_regression', dict(ols_input, numeric_fill=None), 'explicit fill'),
    ('ridge_regression', ols_input, 'ml_fit_summary requires'),
]:
    run(f"SELECT ml_fit_summary('{algo}',{literal(invalid)});", reject=reason)

# R lm reference after median/mode fills. X=model.matrix(m); h=hatvalues(m); e=resid(m)
# A=solve(crossprod(X),t(X)); ci=predict(m,nd,interval='confidence')
# hc=sapply(list(e,e*sqrt(nrow(X)/df.residual(m)),e/sqrt(1-h),e/(1-h)),
#           function(w) sqrt(rowSums(sweep(A,2,w,'*')^2)))
# c(h,rstandard(m),rstudent(m),cooks.distance(m),dffits(m),diag(solve(cor(X[,-1]))),
#   hc,t(ci),t(predict(m,nd,interval='prediction')[,2:3]))
fixture = json.loads((root / 'scripts/ols_diagnostics.json').read_text())
for training, newdata, expected in zip(
    [ols_input, fixture['mtcars']],
    [dict(columns=['g','x'], rows=[[None,None],['B',3.5],['A',20]]),
     dict(columns=['hp','wt'], rows=[[120,3],[200,1],[300,6]])],
    fixture['reference'], strict=True,
):
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / 'diag.db'
        detail = json.loads(run(f"CREATE TABLE fits AS SELECT ml_ols_diagnostics({literal(training)}) result; "
                                "SELECT result FROM fits;", db))
        model = detail['interval_model']
        original = json.loads(run(f"SELECT ml_fit_summary('linear_regression',{literal(training)});"))
        diag = detail['report'].pop('diagnostics')
        if detail['report'] != original['report'] or model['artifact'] != original['artifact']:
            raise ValueError('changed original fit')
        spans = json.loads(run(f"SELECT ml_ols_intervals(result->'interval_model',{literal(newdata)}) "
                               "FROM fits;", db, readonly=True))
        points = json.loads(run(f"SELECT ml_predict_mixed({literal(model['artifact'])},{literal(newdata)});"))
        if spans['confidence'] != 0.95 or [v['fit'] for v in spans['rows']] != points['predictions']:
            raise ValueError('interval center mismatch')
        values = [v[k] for k in ['leverage','rstandard','rstudent','cooks_distance','dffits'] for v in diag['rows']]
        values += [v['vif'] for v in original['report']['coefficients'][1:]]
        values += [v for k in ['HC0','HC1','HC2','HC3'] for v in diag['robust_se'][k]]
        values += [v[k] for v in spans['rows'] for k in ['fit','conf_low','conf_high']]
        values += [v[k] for v in spans['rows'] for k in ['pred_low','pred_high']]
        errors = []
        for i, (got, want) in enumerate(zip(values, expected, strict=True)):
            if not math.isfinite(got) or not math.isclose(got, want, abs_tol=1e-10, rel_tol=1e-10):
                raise ValueError((i, got, want))
            errors.append(abs(got-want))
        print('OLS R reference', len(values), 'max_abs', max(errors))
        for change, reason in [({'scales': [0,1]}, 'invalid interval geometry'),
                               ({'means': []}, 'invalid interval geometry'),
                               ({'factors': [0]*4}, 'singular interval geometry'),
                               ({'factors': [2,0,0,1]}, 'inconsistent interval geometry')]:
            broken = dict(model, geometry={**model['geometry'], **change})
            run(f"SELECT ml_ols_intervals({literal(broken)},{literal(newdata)});", reject=reason)

for invalid_request, reason in [
    (offset, 'unstable interval centering'),
    (dict(columns=['x'], rows=[[1],[2],[3]], target=[1,2,4]), 'two residual degrees'),
    (dict(columns=['x'], rows=[[0],[0],[0],[0],[1]], target=[1,2,3,2,4]), 'unit leverage'),
    (dict(columns=['x'], rows=[[1],[2],[3],[4],[5]], target=[1,2,3,4,7]), 'deleted variance'),
    (dict(columns=['x'], rows=[[1]]*5, target=[1,2,3,4,7]), 'constant'),
    (dict(columns=['x','z'], rows=[[i,2*i] for i in range(5)], target=[1,2,3,4,7]), 'rank deficient'),
]:
    run(f"SELECT ml_ols_diagnostics({literal(invalid_request)});", reject=reason)

# Model-independent evaluation, including a tied score at the decision boundary.
def binary_eval(y, p, **options):
    request = dict(target=y, positive_probability=p, **options)
    return json.loads(run(f"SELECT ml_binary_eval({literal(request)});"))


labels = [0,0,1,0,1,1,0,1]
probs = [.1,.2,.4,.5,.5,.7,.8,.9]
evaluation = binary_eval(labels, probs, groups=4)
if evaluation != binary_eval(labels[::-1], probs[::-1], groups=4):
    raise ValueError('row order changed evaluation')
if (evaluation['youden'] != {'thresholds':[.4], 'j':.5}
        or [evaluation['metrics'][k] for k in ['tp','fp','tn','fn']] != [3,2,2,1]
        or [g['n'] for g in evaluation['calibration']] != [2,3,1,2]
        or not evaluation['hosmer_lemeshow']['sparse']):
    raise ValueError(evaluation)
# Independent pairwise DeLong placements, unlike the sorted production scan.
pos = [p for y,p in zip(labels, probs) if y]
neg = [p for y,p in zip(labels, probs) if not y]
credit = [[float(a>b)+.5*(a==b) for b in neg] for a in pos]
se = math.sqrt(sum(statistics.variance(map(statistics.mean, rows))/size
                   for rows,size in [(credit,len(pos)), (zip(*credit),len(neg))]))
checks = [evaluation['roc_auc'], evaluation['delong_95']['se'], evaluation['delong_95']['low'],
          evaluation['delong_95']['high'], evaluation['average_precision'], evaluation['brier'],
          evaluation['hosmer_lemeshow']['chi_square'], evaluation['hosmer_lemeshow']['p_value']]
for got,want in zip(checks,[.71875,se,.30940462815031516,1.,11/15,.20625,
                            3.1852240896358555,.20339364396113105], strict=True):
    if not math.isclose(got,want,abs_tol=1e-12,rel_tol=1e-12):
        raise ValueError((got,want))
for point,cut in zip(evaluation['curve'], [None,.9,.8,.7,.5,.4,.2,.1], strict=True):
    picked = [y for y,p in zip(labels,probs) if cut is not None and p>=cut]
    if (point['threshold'] != cut or point['recall'] != point['tpr']
            or point['tpr'] != sum(picked)/4 or point['fpr'] != picked.count(0)/4
            or point['precision'] != (sum(picked)/len(picked) if picked else 1.)):
        raise ValueError(point)
small = binary_eval([0,1,0],[0,.4,1])
if (small['delong_95']['status'] != 'insufficient_class_size'
        or small['hosmer_lemeshow']['status'] != 'zero_expected_count'):
    raise ValueError(small)
tied = binary_eval(labels,[.3]*8,threshold=.4)
if tied['metrics']['ppv'] is not None or tied['hosmer_lemeshow']['status'] != 'too_few_groups':
    raise ValueError(tied)
if binary_eval([1,0,1,0],[.9,.8,.7,.6])['youden']['thresholds'] != [.9,.7]:
    raise ValueError('missing tied optima')
for options, reason in [({'groups':2},'groups must'),({'threshold':1.1},'threshold outside'),
                        ({'target':[1]*8},'both classes'),({'target':[0]},'equal length'),
                        ({'positive_probability':[-1]*8},'probability outside')]:
    payload = {**dict(target=labels,positive_probability=probs), **options}
    run(f"SELECT ml_binary_eval({literal(payload)});",reject=reason)

# Score new rows with the saved fit, then feed probabilities directly into SQL.
with tempfile.TemporaryDirectory() as tmp:
    db = Path(tmp) / 'validation.db'
    run(f"CREATE TABLE models AS SELECT ml_fit_summary('logistic_regression',{literal(logit_input)}) "
        "AS fit; SELECT count(*) FROM models;",db)
    batch = literal(dict(columns=['g','x'],rows=[['B',.25],['A',2.5],['B',3.75],['A',1.25]]))
    query = f"SELECT ml_predict_mixed(fit->'artifact',{batch}) AS scored FROM models"
    saved = json.loads(run(query,db,readonly=True))
    actual = json.loads(run("SELECT ml_binary_eval(json_object('target',[0,1,1,0],"
                            f"'positive_probability', scored->'positive_probability')) FROM ({query});",
                            db,readonly=True))
    if actual != binary_eval([0,1,1,0],saved['positive_probability']):
        raise ValueError('saved model evaluation mismatch')
print('Binary evaluation, ties, invalid inputs and held-out scoring passed')
# Held-out predictions on a persisted, labelled tree, including an impure leaf.
with tempfile.TemporaryDirectory() as tmp:
    db = Path(tmp) / 'trees.db'
    data = dict(columns=['x'], rows=[[0]]*4 + [[2]]*4, target=list('aaababbb'))
    batch = literal(dict(columns=['x'], rows=[[-1], [1], [1.5], [3]]))
    mixed_data = literal(dict(data, categorical=[], numeric_fill="mean", category_fill="mode"))
    for name in sorted(binary_trees):
        run(f"CREATE OR REPLACE TABLE fitted AS SELECT ml_train_mixed('{name}',{mixed_data}) m;"
            "SELECT count(*) FROM fitted;", db)
        native = None
        if name != 'rf_classifier':
            live = run(f"SELECT ml_train_model('m','{name}','[0,0,0,1,0,1,1,1]',"
                       "'[[0],[0],[0],[0],[2],[2],[2],[2]]','{}');"
                       "SELECT ml_predict_batch_value('m','[[-1],[1],[1.5],[3]]');")
            native = json.loads(live)
        query = f"SELECT ml_predict_mixed(m,{batch}) scored FROM fitted"
        saved = json.loads(run(query, db, readonly=True))
        prob = saved['positive_probability']
        if name == 'xgboost_binary' and (native != prob or prob[1] != prob[2] or prob[0] >= prob[1]):
            raise ValueError((native, saved))
        if name == 'tree_classifier' and native != [0,0,1,1]:
            raise ValueError(native)
        if saved['classes'] != ['a','b'] or len(prob) != 4:
            raise ValueError(saved)
        if name == 'tree_classifier' and (prob != [.25,.25,.75,.75] or saved['predictions'] != list('aabb')):
            raise ValueError(saved)
        actual = json.loads(run("SELECT ml_binary_eval(json_object('target',[0,0,1,1],"
                                f"'positive_probability', scored->'positive_probability')) FROM ({query});",
                                db, readonly=True))
        auc = sum((a>b) + .5*(a==b) for a in prob[2:] for b in prob[:2])/4
        if actual['roc_auc'] != auc:
            raise ValueError((name, actual, auc))
        print(name, 'held-out', prob, 'AUC', auc)

artifact = json.loads(run(train('decision_tree') + "SELECT ml_export_model('m');"))
ensemble = artifact['model']['ensemble']
ensemble['trees'][0]['Split']['feature_index'] = 2
run(f"SELECT ml_predict_saved({literal(artifact)},'[[0,0]]');", reject='invalid tree ensemble')
ensemble['trees'] = []
run(f"SELECT ml_predict_saved({literal(artifact)},'[[0,0]]');", reject='invalid tree ensemble')
for name, options in [('rf_classifier', {'n_estimators':0}), ('decision_tree', {'max_depth':33}),
                      ('xgboost_binary', {'subsample':1.1})]:
    payload = literal(dict(data, params=options, target=[0]*4+[1]*4))
    run(f"SELECT ml_train_named('{name}',{payload});", reject='invalid parameter')
run("SELECT ml_train_model('m','rf_classifier','[0,1,2]','[[0],[1],[2]]','{}');"
    "SELECT ml_export_model('m');", reject='binary forest requires')
print('Tree artifact and parameter rejection passed')

# Fold-local mixed training, repeated OOF scoring and independent numerical checks.
def resample(name, data, split=None, seed=42, repeats=2, reject=None):
    request = dict(data=data, seed=seed, repeats=repeats,
                   split=split or dict(method='kfold', k=3))
    text = run(f"SELECT ml_resample('{name}',{literal(request)});", reject=reject)
    return {} if reject else json.loads(text)


def check_close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError((actual, expected))


base: dict[str, Any] = dict(columns=['x'], rows=[[i] for i in range(23)], target=[(i*7)%13 for i in range(23)],
            numeric_fill='mean', category_fill='mode', categorical=[])
classes = ['no']*14 + ['yes']*9
holdout = dict(method='holdout', test_fraction=.25)
for name in sorted(portable - {'pca'}):
    binary = name in binary_trees | {'logistic_regression'}
    data = dict(base, target=classes if binary else base['target'],
                params={'lambda': 2} if name == 'ridge_regression' else {})
    result = resample(name, data)
    if result != resample(name, data) or len(result['runs']) != 2:
        raise ValueError((name, 'seed replay'))
    if result['runs'][0]['fold_id'] == result['runs'][1]['fold_id']:
        raise ValueError('repeat reused partition')
    for trial in result['runs'] + resample(name, data, holdout, repeats=1)['runs']:
        folds, scores = trial['fold_id'], trial['scores']
        k = len(trial['folds'])
        if len(folds) != 23 or len(scores) != 23 or k not in (1,3):
            raise ValueError(trial)
        if any((i is None) != (v is None) for i,v in zip(folds,scores)):
            raise ValueError('unmatched score')
        if k == 3 and sorted(folds.count(f) for f in range(k)) != [7,8,8]:
            raise ValueError(folds)
        if k == 1 and folds.count(None) != 17:
            raise ValueError(folds)
        for f, summary in list(enumerate(trial['folds'])) + [(None, trial)]:
            ids = [i for i,v in enumerate(folds) if v is not None and (f is None or v==f)]
            if f is not None and (summary['test_n'] != len(ids) or summary['train_n'] != 23-len(ids)):
                raise ValueError(summary)
            ev = summary['evaluation']
            if binary:
                pos = [scores[i] for i in ids if classes[i]=='yes']
                neg = [scores[i] for i in ids if classes[i]=='no']
                if result['classes'] != ['no','yes'] or (f is not None and len(pos) != (3 if k==3 else 2)):
                    raise ValueError((folds, pos))
                check_close(ev['roc_auc'], sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg)))
                check_close(ev['brier'], sum((scores[i]-(classes[i]=='yes'))**2 for i in ids)/len(ids))
            else:
                errors = [scores[i]-base['target'][i] for i in ids]
                mse = statistics.mean(x*x for x in errors)
                check_close(ev['mse'], mse)
                check_close(ev['rmse'], math.sqrt(mse))
                check_close(ev['mae'], statistics.mean(map(abs,errors)))
                check_close(ev['r2'], 1-mse/statistics.pvariance(base['target'][i] for i in ids))
    print(name, 'resampling passed')

# A high-leverage point and missing values expose global scaling or imputation.
x = [None,1,2,4,7,8,None,11,15,17,20,1000]
y = [5,2,4,8,1,3,0,4,9,11,2,12]
ridge = dict(base, rows=[[v] for v in x], target=y, standardize=True, params={'lambda': 3})
trial = resample('ridge_regression', ridge)['runs'][0]
ids = trial['fold_id']
if ids == resample('ridge_regression', ridge, seed=43)['runs'][0]['fold_id']:
    raise ValueError('seed ignored')
for f in range(3):
    train_ids = [i for i,j in enumerate(ids) if j!=f]
    mu = statistics.mean(x[i] for i in train_ids if x[i] is not None)
    sd = statistics.stdev(mu if x[i] is None else x[i] for i in train_ids)
    z = [0 if v is None else (v-mu)/sd for v in x]
    intercept = statistics.mean(y[i] for i in train_ids)
    slope = sum(z[i]*(y[i]-intercept) for i in train_ids)/(sum(z[i]**2 for i in train_ids)+3)
    for i,j in enumerate(ids):
        if j==f:
            check_close(trial['scores'][i], intercept+slope*z[i])
rare = dict(base, columns=['x','g'], categorical=['g'],
            rows=[[i, 'rare' if i==0 else 'AB'[i%2]] for i in range(23)])
resample('decision_tree', rare, reject='unknown category')
resample('decision_tree', dict(rare, unknown='baseline'))
resample('tree_classifier', dict(base, target=[0]*21+[1]*2), reject='at least k')
resample('tree_classifier', dict(base, target=classes), dict(method='holdout',test_fraction=.01), reject='empty training')
resample('pca', base, reject='unsupported resampling')
resample('linear_regression', base, repeats=0, reject='limits')
resample('linear_regression', base, dict(method='kfold',k=1), reject='expected k')
print('Fold-local ridge reference, rare category and rejection checks passed')
