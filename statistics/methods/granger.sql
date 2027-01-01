-- Test all cause lags jointly, conditional on the effect's own lags.
CREATE OR REPLACE TEMP MACRO ml_stat_granger(cause0,effect0,order0) AS TABLE
WITH inputs AS MATERIALIZED (
 SELECT cause0::DOUBLE[] AS xs,effect0::DOUBLE[] AS ys,order0 AS requested
), checked AS MATERIALIZED (
 SELECT xs,ys,len(ys) AS n0,
 CASE WHEN requested BETWEEN 1 AND 32 AND requested=trunc(requested)
 AND len(xs)=len(ys) AND len(ys)>3*requested+1
 AND list_count(xs)=len(xs) AND list_count(ys)=len(ys)
 AND list_bool_and(list_transform(xs,lambda v:isfinite(v)))
 AND list_bool_and(list_transform(ys,lambda v:isfinite(v)))
 THEN requested::BIGINT ELSE error('granger: expected finite equal lists and integer order 1..32 with n > 3*order+1') END AS k
 FROM inputs
), design AS MATERIALIZED (
 SELECT *,range(1,k+1) AS offsets FROM checked
), fitted AS MATERIALIZED (
 SELECT n0,k,ml_ols_summary(json_object(
 'columns',list_concat(list_transform(offsets,lambda j:'y_lag_'||j),list_transform(offsets,lambda j:'x_lag_'||j)),
 'rows',list_transform(range(k+1,n0+1),lambda i:list_concat(
 list_transform(offsets,lambda j:ys[i-j]),list_transform(offsets,lambda j:xs[i-j]))),
 'target',ys[k+1:],'f_last',k)::VARCHAR)::JSON AS report FROM design
), parsed AS MATERIALIZED (
 SELECT *, (report->'f_test')::STRUCT(df1 BIGINT,df2 BIGINT,statistic DOUBLE,p DOUBLE) AS ft FROM fitted
)
SELECT k AS lag_order,n0-k AS n_used,ft.df1 AS df1,ft.df2 AS df2,ft.statistic AS f_statistic,
 CASE WHEN (report->>'n')::BIGINT=n0-k AND ft.df1=k AND ft.df2=n0-3*k-1
 AND isfinite(ft.statistic) AND ft.statistic>=0 AND ft.p BETWEEN 0 AND 1
 THEN ft.p ELSE error('granger: incompatible OLS report') END AS p_value,report FROM parsed;
