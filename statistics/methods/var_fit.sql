-- Reduced-form VAR(p) with an intercept and a shared lag-major design.
CREATE OR REPLACE TEMP MACRO ml_stat__fit_var(names0,rows0,order0,xnames0,xrows0,with_x0) AS TABLE
WITH inputs AS MATERIALIZED (
 SELECT names0::VARCHAR[] AS labels,rows0::DOUBLE[][] AS y,order0 AS requested,
 xnames0::VARCHAR[] AS xlabels,xrows0::DOUBLE[][] AS ex
), checked AS MATERIALIZED (
 SELECT labels,y,xlabels,ex,len(xlabels) AS q,len(labels) AS m,len(y) AS n,
 CASE WHEN len(labels)>=2 AND list_unique(list_concat(labels,xlabels))=len(labels)+len(xlabels)
 AND (NOT with_x0 OR (len(xlabels)>0 AND list_bool_and(list_transform(xlabels,lambda s:len(trim(s))>0))
 AND len(ex)=len(y) AND list_count(ex)=len(ex) AND list_bool_and(list_transform(ex,lambda r:
 len(r)=len(xlabels) AND list_count(r)=len(r) AND list_bool_and(list_transform(r,lambda v:isfinite(v)))))))
 AND list_bool_and(list_transform(labels,lambda s:len(trim(s))>0))
 AND requested BETWEEN 1 AND 32 AND requested=trunc(requested)
 AND len(labels)*requested+len(xlabels)<=64 AND len(y)>requested*(len(labels)+1)+len(xlabels)+1
 AND list_count(y)=len(y) AND list_bool_and(list_transform(y,lambda r:
 len(r)=len(labels) AND list_count(r)=len(r) AND list_bool_and(list_transform(r,lambda v:isfinite(v)))))
 THEN requested::BIGINT ELSE error('fit_var: expected unique names, finite rectangular rows, aligned drivers, valid lag and sufficient data') END AS k
 FROM inputs
), design AS MATERIALIZED (
 SELECT *,list_transform(range(1,m*k+q+1),lambda j:'x'||j) AS terms,
 list_transform(range(k+1,n+1),lambda i:list_concat(flatten(list_reverse(y[i-k:i-1])),coalesce(ex[i],[]::DOUBLE[]))) AS features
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
SELECT n-k AS n_used,{'kind':CASE WHEN with_x0 THEN 'varx-intercept-v1' ELSE 'var-intercept-v1' END,'series':labels,'lag_order':k,
 'weights':weights,'history':flatten(list_reverse(y[n-k+1:]))} AS point_model,xlabels,reports
FROM design CROSS JOIN packed;

CREATE OR REPLACE TEMP MACRO ml_stat_fit_var(names0,rows0,order0) AS TABLE
SELECT n_used,point_model AS model,reports
FROM ml_stat__fit_var(names0,rows0,order0,[]::VARCHAR[],[]::DOUBLE[][],false);

CREATE OR REPLACE TEMP MACRO ml_stat_fit_varx(names0,rows0,order0,xnames0,xrows0) AS TABLE
SELECT n_used,struct_insert(point_model,exogenous:=xlabels) AS model,reports
FROM ml_stat__fit_var(names0,rows0,order0,xnames0,xrows0,true);
