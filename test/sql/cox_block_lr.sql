-- R survival::coxph with and without three indicators, same 109 complete cases.
WITH d AS (
 SELECT i,1+i*7%13 AS t,(i%5<>0)::INT AS e,1+i%4 AS g FROM range(1,121) r(i)
 WHERE i%19<>0 AND i%23<>0
), fit AS MATERIALIZED (
 SELECT ml_cox_summary(json_object('time',list(t ORDER BY i),'event',list(e ORDER BY i),
 'x',list([i%7-3,i%3,(g=2)::INT,(g=3)::INT,(g=4)::INT] ORDER BY i),
 'ties','efron','lr_last',3)::VARCHAR)::JSON AS r FROM d
)
SELECT IF((r->>'$.lr_test.df')::INT=3 AND (r->>'n')::INT=109
 AND abs((r->>'$.lr_test.chisq')::DOUBLE-.28111635869709062)<1e-9
 AND abs((r->>'$.lr_test.p')::DOUBLE-.96353995747712717)<1e-9,
 'Cox block LR OK',error('adjusted block LR mismatch')) FROM fit;
