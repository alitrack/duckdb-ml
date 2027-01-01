#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
"${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" <<'SQL'
-- MASS::stepAIC, scope ~1 through ~a+b+c. Forward starts at ~1.
CREATE TEMP TABLE step_data AS SELECT list([i%7,i%11,i%3] ORDER BY i) AS xs,
 list(2*(i%7)+(i*i%17)/3.0 ORDER BY i) AS y,
 list((((37*i+i*i)%101)<12+12*(i%7))::INT ORDER BY i) AS z,
 list((i*7)%23+1+2*(i%7) ORDER BY i) AS t,
 list((i%5!=0)::INT ORDER BY i) AS e FROM range(1,101) r(i);
CREATE TEMP TABLE results AS SELECT
 ml_step_aic(json_object('family','ols','direction','both','columns',['a','b','c'],'rows',xs,'target',y,'start',['b','c'])::VARCHAR)::JSON AS mixed,
 ml_step_aic(json_object('family','logit','direction','forward','columns',['a','b','c'],'rows',xs,'target',z,'start',[])::VARCHAR)::JSON AS logistic,
 ml_step_aic(json_object('family','cox','direction','backward','columns',['a','b','c'],'rows',xs,'target',e,'time',t,'ties','breslow')::VARCHAR)::JSON AS br,
 ml_step_aic(json_object('family','cox','direction','forward','columns',['a','b','c'],'rows',xs,'target',e,'time',t,'ties','efron','start',[])::VARCHAR)::JSON AS ef
FROM step_data;
SELECT IF((mixed->>'$.path[*].action')::VARCHAR[]=['start','add','drop','drop']
 AND (mixed->>'$.path[*].term')::VARCHAR[]=['a','c','b']
 AND abs((mixed->>'score')::DOUBLE-129.141599671712)<1e-8
 AND abs((mixed->>'$.drop1[0].score')::DOUBLE-300.741500297618)<1e-8
 AND (logistic->'selected')::VARCHAR[]=['a','b']
 AND abs((logistic->>'score')::DOUBLE-120.017584803462)<1e-8
 AND abs((logistic->>'$.drop1[0].score')::DOUBLE-140.717225165483)<1e-8
 AND abs((br->>'score')::DOUBLE-565.505255162802)<1e-8
 AND abs((ef->>'$.path[0].score')::DOUBLE-582.078192193924)<1e-8
 AND abs((ef->>'score')::DOUBLE-557.311500050624)<1e-8,
 'Step AIC OK',error('stepwise mismatch')) FROM results;
SQL
