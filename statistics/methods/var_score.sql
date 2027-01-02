-- Forecast from the last observed row. All equations advance simultaneously.
CREATE OR REPLACE TEMP MACRO ml_stat__forecast_var(model0,horizon0,expected0,xnames0,future0,with_x0) AS TABLE
WITH RECURSIVE inputs AS MATERIALIZED (
 SELECT model0 AS v,horizon0 AS h,expected0::VARCHAR[] AS expected,
 xnames0::VARCHAR[] AS xlabels,future0::DOUBLE[][] AS future
), params AS (
 SELECT *,len(v.series) AS m,len(v.history) AS width0 FROM inputs
), checked AS MATERIALIZED (
 SELECT v,m,width0,future,
 CASE WHEN v.kind=(CASE WHEN with_x0 THEN 'varx-intercept-v1' ELSE 'var-intercept-v1' END)
 AND (NOT with_x0 OR (len(expected)>0 AND xlabels=expected
 AND list_unique(list_concat(v.series,expected))=m+len(expected)
 AND list_bool_and(list_transform(expected,lambda s:len(trim(s))>0))
 AND len(future)=h AND list_count(future)=h AND list_bool_and(list_transform(future,lambda r:
 len(r)=len(expected) AND list_count(r)=len(r) AND list_bool_and(list_transform(r,lambda x:isfinite(x)))))))
 AND m>=2 AND list_unique(v.series)=m
 AND list_bool_and(list_transform(v.series,lambda s:len(trim(s))>0))
 AND v.lag_order=trunc(v.lag_order) AND v.lag_order BETWEEN 1 AND 32 AND width0=m*v.lag_order AND width0+len(expected)<=64
 AND len(v.weights)=m AND list_count(v.weights)=m
 AND list_bool_and(list_transform(v.weights,lambda r:len(r)=width0+len(expected)+1))
 AND len(list_filter(list_concat(v.history,flatten(v.weights)),lambda x:x IS NULL OR NOT isfinite(x)))=0
 AND h BETWEEN 1 AND 10000 AND h=trunc(h)
 THEN h::BIGINT ELSE error('forecast_var: invalid model, mismatched future drivers or integer horizon outside 1..10000') END AS steps
 FROM params
), path(step_no,state0) AS (
 SELECT 0,v.history FROM checked
 UNION ALL
 SELECT step_no+1,list_concat(list_transform(v.weights,lambda b:b[1]+list_inner_product(b[2:],list_concat(state0,coalesce(future[step_no+1],[]::DOUBLE[])))),
 state0[1:width0-m]) FROM path CROSS JOIN checked WHERE step_no<steps
)
SELECT step_no AS horizon,v.series AS series,
 CASE WHEN list_bool_and(list_transform(state0[1:m],lambda x:isfinite(x))) THEN state0[1:m]
 ELSE error('forecast_var: nonfinite forecast') END AS prediction
FROM path CROSS JOIN checked WHERE step_no>0 ORDER BY step_no;

CREATE OR REPLACE TEMP MACRO ml_stat_forecast_var(model0,horizon0) AS TABLE
FROM ml_stat__forecast_var(model0,horizon0,[]::VARCHAR[],[]::VARCHAR[],[]::DOUBLE[][],false);

CREATE OR REPLACE TEMP MACRO ml_stat_forecast_varx(model0,xnames0,future0) AS TABLE
WITH scenario AS MATERIALIZED (SELECT model0 AS saved,future0::DOUBLE[][] AS inputs_x,xnames0 AS columns_x)
SELECT horizon,series,prediction FROM scenario s,
LATERAL ml_stat__forecast_var(s.saved,len(s.inputs_x),s.saved.exogenous,s.columns_x,s.inputs_x,true)
ORDER BY horizon;
