-- Trailing means use only prior observations. All order candidates share the same targets.
CREATE OR REPLACE TEMP MACRO ml_stat__sma_input(observations, width0) AS TABLE
WITH args AS MATERIALIZED (SELECT observations::DOUBLE[] AS y,width0 AS w)
SELECT y,len(y) AS n,w::BIGINT AS k FROM args
WHERE CASE WHEN w=trunc(w) AND w BETWEEN 1 AND len(y)-1 AND list_count(y)=len(y)
 AND list_bool_and(list_transform(y,lambda x:isfinite(x))) THEN true
 ELSE error('SMA: expected finite observations and integer width in 1..n-1') END;

CREATE OR REPLACE TEMP MACRO ml_stat_fit_sma(observations, width0) AS TABLE
WITH series AS (FROM ml_stat__sma_input(observations,width0)), estimates AS MATERIALIZED (
 SELECT *,list_transform(range(1,n+1),lambda i: CASE WHEN i>k THEN list_avg(y[i-k:i-1]) END) AS fitted
 FROM series
), errors AS (
 SELECT *,list_transform(fitted,lambda f,i:y[i]-f) AS residuals FROM estimates
)
SELECT fitted,residuals,n-k AS n_used,{'kind':'sma-v1','history':y[-k:]} AS model FROM errors
WHERE CASE WHEN list_bool_and(list_transform(residuals,lambda e:isfinite(e))) THEN true
 ELSE error('SMA: nonfinite error') END;

CREATE OR REPLACE TEMP MACRO ml_stat_sma_order(observations, max_width0) AS TABLE
WITH series AS (FROM ml_stat__sma_input(observations,max_width0)), candidates AS (
 SELECT *,unnest(range(1,k+1)) AS width FROM series
 WHERE CASE WHEN k::HUGEINT*(k+1)*(n-k)<=200000000 THEN true
 ELSE error('SMA: search exceeds 100000000 window elements, reduce maximum width') END
), scores AS MATERIALIZED (
 SELECT width,n-k AS n_used,sqrt(list_avg(list_transform(range(k+1,n+1),
 lambda i:(y[i]-list_avg(y[i-width:i-1]))^2))) AS rmse FROM candidates
)
SELECT *,row_number() OVER (ORDER BY rmse,width)=1 AS selected FROM scores
WHERE CASE WHEN isfinite(rmse) THEN true ELSE error('SMA: nonfinite RMSE') END ORDER BY width;

CREATE OR REPLACE TEMP MACRO ml_stat_forecast_sma(model0,horizon0) AS TABLE
WITH RECURSIVE args AS MATERIALIZED (SELECT model0 AS v,horizon0 AS h), checked AS MATERIALIZED (
 SELECT v.history::DOUBLE[] AS history,CASE WHEN v.kind='sma-v1' AND len(v.history)>0
 AND list_count(v.history)=len(v.history) AND list_bool_and(list_transform(v.history,lambda x:isfinite(x)))
 AND h=trunc(h) AND h BETWEEN 1 AND 10000 THEN h::BIGINT
 ELSE error('SMA: invalid model or integer horizon outside 1..10000') END AS steps FROM args
), path(step_no,buf) AS (
 SELECT 0,history FROM checked
 UNION ALL
 SELECT step_no+1,list_append(buf[2:],list_avg(buf)) FROM path CROSS JOIN checked WHERE step_no<steps
)
SELECT step_no AS horizon,CASE WHEN isfinite(buf[-1]) THEN buf[-1]
 ELSE error('SMA: nonfinite forecast') END AS prediction FROM path WHERE step_no>0 ORDER BY step_no;
