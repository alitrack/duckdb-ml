-- Forecast from the last observed row. All equations advance simultaneously.
CREATE OR REPLACE TEMP MACRO ml_stat_forecast_var(model0,horizon0) AS TABLE
WITH RECURSIVE inputs AS MATERIALIZED (
 SELECT model0 AS v,horizon0 AS h
), params AS (
 SELECT *,len(v.series) AS m,len(v.history) AS width0 FROM inputs
), checked AS MATERIALIZED (
 SELECT v,m,width0,
 CASE WHEN v.kind='var-intercept-v1' AND m>=2 AND list_unique(v.series)=m
 AND list_bool_and(list_transform(v.series,lambda s:len(trim(s))>0))
 AND v.lag_order BETWEEN 1 AND 32 AND width0=m*v.lag_order AND width0<=64
 AND len(v.weights)=m AND list_count(v.weights)=m
 AND list_bool_and(list_transform(v.weights,lambda r:len(r)=width0+1))
 AND len(list_filter(list_concat(v.history,flatten(v.weights)),lambda x:x IS NULL OR NOT isfinite(x)))=0
 AND h BETWEEN 1 AND 10000 AND h=trunc(h)
 THEN h::BIGINT ELSE error('forecast_var: invalid model or integer horizon outside 1..10000') END AS steps
 FROM params
), path(step_no,state0) AS (
 SELECT 0,v.history FROM checked
 UNION ALL
 SELECT step_no+1,list_concat(list_transform(v.weights,lambda b:b[1]+list_inner_product(b[2:],state0)),
 state0[1:width0-m]) FROM path CROSS JOIN checked WHERE step_no<steps
)
SELECT step_no AS horizon,v.series AS series,
 CASE WHEN list_bool_and(list_transform(state0[1:m],lambda x:isfinite(x))) THEN state0[1:m]
 ELSE error('forecast_var: nonfinite forecast') END AS prediction
FROM path CROSS JOIN checked WHERE step_no>0 ORDER BY step_no;
