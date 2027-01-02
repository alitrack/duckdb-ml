CREATE OR REPLACE TEMP MACRO ml_stat_fit_mean(observations) AS TABLE
WITH args AS MATERIALIZED (SELECT observations::DOUBLE[] AS ys), summary AS (
 SELECT ys,list_count(ys) AS n_used,list_avg(ys) AS mu,list_stddev_samp(ys) AS s FROM args
), checked AS MATERIALIZED (
 SELECT *,n_used-1 AS df FROM summary WHERE CASE WHEN n_used>=2 AND isfinite(mu) AND isfinite(s) THEN true
 ELSE error('mean: need at least two finite observations') END
)
SELECT list_transform(ys,lambda x: mu) AS fitted,list_transform(ys,lambda x: x-mu) AS residuals,n_used,
 {'kind':'mean-v1','levels':[mu],'scale':s*sqrt(1+1/n_used),
  'critical':ml_t_critical(df::VARCHAR)::JSON::DOUBLE[]} AS model FROM checked;
