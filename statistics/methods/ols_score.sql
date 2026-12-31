-- Pure DuckDB. Geometry stores V diag(1/s) in column-major order.
CREATE OR REPLACE TEMP MACRO ml_stat_score_ols(model0,dictionary0,names0,rows0) AS TABLE
WITH encoded AS MATERIALIZED (FROM ml_stat_apply_design(dictionary0,names0,rows0)),
params AS (SELECT *,model0 AS m,(model0).geometry AS g,len(columns) AS p0 FROM encoded),
checked AS MATERIALIZED (
 SELECT * FROM params WHERE CASE WHEN m.kind='ols-interval-v1' AND m.columns=columns
 AND g.n>p0+2 AND g.sigma>0 AND m.critical>0 AND isfinite(g.sigma) AND isfinite(m.critical)
 AND isfinite(m.intercept) AND len(m.beta)=p0 AND len(g.means)=p0 AND len(g.scales)=p0
 AND len(g.factors)=p0*p0 AND list_min(g.scales)>0
 AND len(list_filter(list_concat(m.beta,g.means,g.scales,g.factors),lambda x:x IS NULL OR NOT isfinite(x)))=0
 THEN true ELSE error('score_ols: invalid model or column order') END
), cases0 AS (
 SELECT unnest(row_ids) AS row_id,unnest(features) AS x0,m,g,p0 FROM checked
), standardized AS (
 SELECT *,list_transform(range(1,p0+1),lambda j:(x0[j]-g.means[j])/g.scales[j]) AS z,
 m.intercept+list_inner_product(x0,m.beta) AS fit FROM cases0
), leverage AS (
 SELECT row_id,fit,m.critical*g.sigma AS mult,1.0/g.n+list_sum(list_transform(range(p0),
 lambda j:pow(list_inner_product(z,g.factors[j*p0+1:(j+1)*p0]),2))) AS h FROM standardized
), bounds AS (
 SELECT row_id,fit,fit-mult*sqrt(h) AS conf_low,fit+mult*sqrt(h) AS conf_high,
 fit-mult*sqrt(1+h) AS pred_low,fit+mult*sqrt(1+h) AS pred_high FROM leverage
)
FROM bounds WHERE CASE WHEN isfinite(pred_low) AND isfinite(pred_high) AND pred_low<conf_low
 AND conf_low<fit AND fit<conf_high AND conf_high<pred_high THEN true
 ELSE error('score_ols: unstable interval') END ORDER BY row_id;
