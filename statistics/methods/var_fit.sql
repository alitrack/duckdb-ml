-- Reduced-form VAR(p) with an intercept and a shared lag-major design.
CREATE OR REPLACE TEMP MACRO ml_stat_fit_var(names0,rows0,order0) AS TABLE
WITH inputs AS MATERIALIZED (
 SELECT names0::VARCHAR[] AS labels,rows0::DOUBLE[][] AS y,order0 AS requested
), checked AS MATERIALIZED (
 SELECT labels,y,len(labels) AS m,len(y) AS n,
 CASE WHEN len(labels)>=2 AND list_unique(labels)=len(labels)
 AND list_bool_and(list_transform(labels,lambda s:len(trim(s))>0))
 AND requested BETWEEN 1 AND 32 AND requested=trunc(requested)
 AND len(labels)*requested<=64 AND len(y)>requested*(len(labels)+1)+1
 AND list_count(y)=len(y) AND list_bool_and(list_transform(y,lambda r:
 len(r)=len(labels) AND list_count(r)=len(r) AND list_bool_and(list_transform(r,lambda v:isfinite(v)))))
 THEN requested::BIGINT ELSE error('fit_var: expected unique names, finite rectangular rows, valid lag and sufficient data') END AS k
 FROM inputs
), design AS MATERIALIZED (
 SELECT *,list_transform(range(1,m*k+1),lambda j:'x'||j) AS terms,
 list_transform(range(k+1,n+1),lambda i:flatten(list_reverse(y[i-k:i-1]))) AS features
 FROM checked
), equations AS MATERIALIZED (
 SELECT *,unnest(range(1,m+1)) AS eq FROM design
), fits AS MATERIALIZED (
 SELECT eq,ml_ols_summary(json_object('columns',terms,'rows',features,
 'target',list_transform(y[k+1:],lambda r:r[eq]))::VARCHAR)::JSON AS report FROM equations
), packed AS (
 SELECT list(report ORDER BY eq) AS reports,
 list((report->>'$.coefficients[*].estimate')::DOUBLE[] ORDER BY eq) AS weights FROM fits
)
SELECT n-k AS n_used,{'kind':'var-intercept-v1','series':labels,'lag_order':k,
 'weights':weights,'history':flatten(list_reverse(y[n-k+1:]))} AS model,reports
FROM design CROSS JOIN packed;
