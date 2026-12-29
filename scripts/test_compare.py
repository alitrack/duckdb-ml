"""Exercise paired comparisons in independent DuckDB CLI processes."""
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
    assert math.isclose(a,b,abs_tol=1e-12,rel_tol=2e-10), (a,b)


from itertools import combinations
from statistics import mean, variance
import random


def compare(data, error=None):
    return query(f'ml_compare({literal(data)})', error)


def request(y, *scores, kind='binary') -> dict:
    return dict(kind=kind, target=y, models=[dict(name=str(i), scores=s) for i,s in enumerate(scores)])


def check(y,a,b,row):
    # Explicit positive-by-negative contrast matrix, independent of sorted ranks.
    def win(x,z):
        return (x>z)+.5*(x==z)
    matrix=[[win(a[i],a[j])-win(b[i],b[j]) for j,v in enumerate(y) if not v]
            for i,u in enumerate(y) if u]
    case=list(map(mean,matrix))
    control=list(map(mean,zip(*matrix)))
    se=math.sqrt(variance(case)/len(case)+variance(control)/len(control))
    close(row['delta']['roc_auc'],mean(case))
    d=row['delong']
    close(d['se'],se)
    if se:
        close(d['p'],math.erfc(abs(mean(case)/se)/math.sqrt(2)))
        close(d['z'],mean(case)/se)
    else:
        assert d['p'] is None and d['status']=='zero_variance'
    left=sum((x>=.5)==v and (z>=.5)!=v for x,z,v in zip(a,b,y))
    right=sum((x>=.5)!=v and (z>=.5)==v for x,z,v in zip(a,b,y))
    n=left+right
    m=row['mcnemar']
    assert (left,right)==(m['left_only_correct'],m['right_only_correct'])
    close(m['p'],min(1,2*sum(math.comb(n,i) for i in range(min(left,right)+1))/2**n))


rng=random.Random(73)
for _ in range(12):
    y=[0,1,0,1]+[rng.randrange(2) for i in range(17)]
    scores=[[rng.randrange(7)/6 for _ in y] for _ in range(4)]
    data=request(y,*scores)
    grid=[.1,.5,.9]
    result=compare(dict(data,decision_thresholds=grid))
    for (i,j),row in zip(combinations(range(4),2),result['pairs'],strict=True):
        assert (row['left'],row['right'])==(str(i),str(j))
        check(y,scores[i],scores[j],row)
    for model,s in zip(result['models'],scores,strict=True):
        direct=evaluate('binary',dict(target=y,positive_probability=s,decision_thresholds=grid))
        assert model['evaluation']==direct
print('72 paired DeLong/McNemar checks and 48 curve replays passed')
y=[0,1]*12
scores=[[rng.randrange(7)/6 for _ in y] for _ in range(4)]
data=request(y,*scores)
boot=dict(seed=42,repeats=300)
args=dict(data,bootstrap=boot)
first=compare(args)
assert first==compare(args)
rev=compare(dict(args,models=args['models'][::-1]))
reverse={(v['right'],v['left']):v for v in rev['pairs']}
for before in first['pairs']:
    after=reverse[before['left'],before['right']]
    for name,ci in before['bootstrap']['intervals'].items():
        close(ci['low'],-after['bootstrap']['intervals'][name]['high'])
for kind in ['binary','regression']:
    pair=compare(dict(request(y,scores[0],scores[0],kind=kind),bootstrap=boot))['pairs'][0]
    assert all(ci==dict(low=0,high=0,constant=True) for ci in pair['bootstrap']['intervals'].values())
    if kind=='binary':
        assert pair['delong']['p'] is None and pair['mcnemar']['p']==1
r=compare(dict(request([0,1],[0,1],[1,0])))['pairs'][0]
assert r['delong']['status']=='insufficient_class_size'
reg=compare(dict(request([1,2,3],[2,3,4],[1,2,3],kind='regression'),bootstrap=boot))['pairs'][0]
assert reg['delta']==dict(rmse=1,mae=1) and reg['bootstrap']['intervals']['rmse']['low']==1
compare(request(y,y),'2..16')
compare(request(y,y,y[:-1]),'aligned')
compare(dict(data,models=[data['models'][0]]*2),'unique')
compare(dict(data,threshold=2),'threshold outside')
compare(dict(data,kind='regression',threshold=.5),'require binary')
compare(dict(request(y,*([y]*16)),bootstrap=dict(boot,repeats=10000)),'budget')
print('Shared draws, swaps, degeneracy and rejection passed')
