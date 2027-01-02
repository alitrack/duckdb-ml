-- Keep missing slots in time order. Only earlier observations of the same phase can predict a row.
CREATE OR REPLACE TEMP MACRO ml_stat_fit_naive(observations, period0:=1) AS TABLE
WITH args AS MATERIALIZED (SELECT observations::DOUBLE[] AS ys,period0 AS p), checked AS (
 SELECT ys,CASE WHEN p=trunc(p) AND p BETWEEN 1 AND len(ys)-1 AND list_bool_and(list_transform(ys,lambda x: isfinite(x)))
 THEN p::BIGINT ELSE error('naive: expected finite data and integer period in 1..n-1') END AS m FROM args
), points AS (
 SELECT unnest(ys) AS y,generate_subscripts(ys,1) AS i,m FROM checked
), history AS (
 SELECT *,lag(y IGNORE NULLS) OVER (PARTITION BY i%m ORDER BY i) AS pred,
 last_value(y IGNORE NULLS) OVER (PARTITION BY i%m ORDER BY i ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS state
 FROM points
), summary AS (
 SELECT list(pred ORDER BY i) AS fitted,list(y-pred ORDER BY i) AS residuals,
 count(y-pred) AS n_used,avg((y-pred)^2) AS mse,list(state ORDER BY i) AS states,max(m) AS period FROM history
), result AS (SELECT *,states[-period:] AS cycle FROM summary)
SELECT fitted,residuals,n_used, {'kind':'naive-v1','levels':cycle,'scale':sqrt(mse),'critical':[1.2815515655446004,1.959963984540054]::DOUBLE[]} AS model FROM result
WHERE CASE WHEN isfinite(mse) AND list_count(cycle)=period THEN true
 ELSE error('naive: need every phase and at least one finite error pair') END;

CREATE OR REPLACE TEMP MACRO ml_stat_forecast_baseline(model0,horizon0) AS TABLE
WITH args AS MATERIALIZED (SELECT model0 AS v,horizon0 AS h), checked AS MATERIALIZED (
 SELECT v,len(v.levels) AS m,CASE WHEN h=trunc(h) AND h BETWEEN 1 AND 10000
 AND (v.kind='naive-v1' OR (v.kind='mean-v1' AND m=1)) AND m>0 AND list_count(v.levels)=m
 AND list_bool_and(list_transform(v.levels,lambda x: isfinite(x))) AND isfinite(v.scale) AND v.scale>=0
 AND len(v.critical)=2 AND v.critical[1]>0 AND v.critical[2]>v.critical[1] AND isfinite(v.critical[2])
 THEN h::BIGINT ELSE error('baseline: invalid model or integer horizon outside 1..10000') END AS n FROM args
), steps AS (SELECT unnest(range(1,n+1)) AS horizon,m,v FROM checked)
SELECT horizon,v.levels[1+(horizon-1)%m] AS prediction,
 v.scale*sqrt(CASE WHEN v.kind='mean-v1' THEN 1 ELSE 1+(horizon-1)//m END) AS std_error,
 prediction-v.critical[1]*std_error AS lower80,prediction+v.critical[1]*std_error AS upper80,
 prediction-v.critical[2]*std_error AS lower95,prediction+v.critical[2]*std_error AS upper95
FROM steps ORDER BY horizon;
