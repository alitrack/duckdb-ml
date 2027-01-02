-- Fit once and keep the joint innovation covariance with its point model.
CREATE OR REPLACE TEMP MACRO ml_stat_fit_var_interval(names0, rows0, order0) AS TABLE
WITH fitted0 AS MATERIALIZED (
 SELECT n_used,model,reports,(reports[1]->>'df_residual')::BIGINT AS df,
 list_transform(reports,lambda r:(r->'residuals')::DOUBLE[]) AS residual_matrix
 FROM ml_stat_fit_var(names0,rows0,order0)
)
SELECT n_used,{'model':model,'covariance':CASE WHEN df>=len(model.series) THEN
 list_transform(residual_matrix,lambda x:list_transform(residual_matrix,
 lambda y:list_inner_product(x,y)/df)) ELSE error('VAR intervals: insufficient residual degrees of freedom') END}
 AS interval_model,reports FROM fitted0;

CREATE OR REPLACE TEMP MACRO ml_stat_forecast_var_interval(saved0,horizon0,level0) AS TABLE
WITH args0 AS MATERIALIZED (
 SELECT saved0 AS bundle,CASE WHEN horizon0 BETWEEN 1 AND 10000 AND horizon0=trunc(horizon0) THEN horizon0::BIGINT
 ELSE error('VAR intervals: expected integer horizon 1..10000') END AS ahead0,level0::DOUBLE AS coverage
), bands0 AS MATERIALIZED (
 SELECT ml_var_widths(json_object('model',bundle.model,'covariance',bundle.covariance,
 'horizon',ahead0,'level',coverage)::VARCHAR)::JSON::DOUBLE[][][] AS bands FROM args0
), widths0 AS MATERIALIZED (
 SELECT generate_subscripts(bands,1) AS h0,unnest(bands) AS band FROM bands0
), points0 AS MATERIALIZED (
 SELECT horizon,series,prediction,coverage FROM args0 a,
 LATERAL ml_stat_forecast_var(a.bundle.model,a.ahead0)
), bounds0 AS (
 SELECT horizon,series,prediction,coverage,list_transform(band,lambda x:x[1]) AS std_error,
 list_transform(prediction,lambda x,i:x-band[i][2]) AS lower_bound,
 list_transform(prediction,lambda x,i:x+band[i][2]) AS upper_bound
 FROM points0 JOIN widths0 ON horizon=h0
)
SELECT * FROM bounds0 WHERE CASE WHEN list_bool_and(list_transform(
 list_concat(lower_bound,upper_bound),lambda x:isfinite(x))) THEN true
 ELSE error('VAR interval outside numerical range') END ORDER BY horizon;
