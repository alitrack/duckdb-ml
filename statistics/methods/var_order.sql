-- Compare intercept VARs over identical response rows for every candidate.
CREATE OR REPLACE TEMP MACRO ml_stat_var_order(names0,rows0,max_lag0) AS TABLE
WITH inputs AS MATERIALIZED (
 SELECT names0::VARCHAR[] AS labels,rows0::DOUBLE[][] AS y,max_lag0 AS requested
), checked AS MATERIALIZED (
 SELECT labels,y,len(labels) AS m,
 CASE WHEN requested BETWEEN 1 AND 32 AND requested=trunc(requested)
 AND len(labels)>=2 AND len(labels)*requested<=64
 AND len(y)-requested >= len(labels)*(requested+1)+1
 THEN requested::BIGINT ELSE error('var_order: expected integer maximum lag 1..32, m*max_lag <= 64 and enough residual degrees of freedom') END AS top_lag
 FROM inputs
), candidates AS MATERIALIZED (
 SELECT *,unnest(range(1,top_lag+1)) AS k FROM checked
), errors0 AS MATERIALIZED (
 SELECT k,m,n_used AS n,list_transform(reports,lambda r:(r->'residuals')::DOUBLE[]) AS e
 FROM candidates c,LATERAL ml_stat_fit_var(c.labels,c.y[c.top_lag-c.k+1:],c.k)
),
-- Project each residual vector on its predecessors. The product of the
-- orthogonal sums of squares is det(E' E). Intercepts center OLS residuals.
projections AS MATERIALIZED (
 SELECT *,unnest(range(2,m+1)) AS j FROM errors0
), aux AS MATERIALIZED (
 SELECT k,m,n,j,ml_ols_summary(json_object(
 'columns',list_transform(range(1,j),lambda a:'e'||a),
 'rows',list_transform(range(1,n+1),lambda i:list_transform(range(1,j),lambda a:e[a][i])),
 'target',e[j])::VARCHAR)::JSON AS r FROM projections
), factors AS (
 SELECT k,m,n,1 AS j,ln(list_inner_product(e[1],e[1])) AS log_ss FROM errors0
 UNION ALL
 SELECT k,m,n,j,2*ln((r->>'sigma')::DOUBLE)+ln(n-j) FROM aux
), system0 AS (
 SELECT k,m,n,m*k+1 AS q,sum(log_ss ORDER BY j)-m*ln(n) AS log_det
 FROM factors GROUP BY k,m,n
), metrics AS MATERIALIZED (
 SELECT k,n,log_det,log_det+2.0*m*q/n AS aic,
 log_det+2*ln(ln(n))*m*q/n AS hq,log_det+ln(n)*m*q/n AS bic,
 log_det+m*ln((n+q)/(n-q)) AS log_fpe FROM system0
)
SELECT k AS lag_order,n AS n_used,log_det,aic,hq,bic,
 CASE WHEN isfinite(exp(log_fpe)) AND exp(log_fpe)>0 THEN exp(log_fpe)
 ELSE error('var_order: FPE out of range') END AS fpe,
 row_number() OVER (ORDER BY aic,k)=1 AS best_aic,
 row_number() OVER (ORDER BY hq,k)=1 AS best_hq,
 row_number() OVER (ORDER BY bic,k)=1 AS best_bic,
 row_number() OVER (ORDER BY log_fpe,k)=1 AS best_fpe
FROM metrics ORDER BY k;
