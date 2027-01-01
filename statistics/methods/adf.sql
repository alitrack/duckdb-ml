-- Augmented Dickey-Fuller, constant and linear trend, stationary alternative.
CREATE OR REPLACE TEMP MACRO ml_stat_adf(series0, differences0 := 0, lag0 := NULL) AS TABLE
WITH inputs AS MATERIALIZED (
 SELECT series0::DOUBLE[] AS raw_x, differences0 AS d0, lag0 AS requested
), checked AS MATERIALIZED (
 SELECT raw_x, requested,
 CASE WHEN d0 BETWEEN 0 AND 2 AND d0=trunc(d0) AND len(raw_x)>4+d0
 AND list_count(raw_x)=len(raw_x) AND list_bool_and(list_transform(raw_x, lambda v:isfinite(v)))
 THEN d0::BIGINT ELSE error('adf: expected finite series and differences 0..2 with length > 4 + differences') END AS d
 FROM inputs
), series AS MATERIALIZED (
 SELECT d, requested, list_reduce(list_transform(range(d),lambda j:[]::DOUBLE[]),
 lambda a,unused:list_transform(range(2,len(a)+1),lambda i:a[i]-a[i-1]),raw_x) AS x FROM checked
), orders AS MATERIALIZED (
 SELECT d,x,len(x)-1 AS n,coalesce(requested,trunc(pow(len(x)-1,1.0/3))) AS k0 FROM series
), design AS MATERIALIZED (
 SELECT d,x,n,CASE WHEN k0 BETWEEN 0 AND 62 AND k0=trunc(k0) AND n>2*k0+3
 THEN k0::BIGINT ELSE error('adf: expected integer lag 0..62 and positive residual degrees of freedom') END AS k,
 list_transform(range(1,n+1),lambda i:x[i+1]-x[i]) AS dy FROM orders
), fitted AS MATERIALIZED (
 SELECT d,n,k,ml_ols_summary(json_object(
 'columns',list_concat(['level','time'],list_transform(range(1,k+1),lambda j:'diff_'||j)),
 'rows',list_transform(range(k+1,n+1),lambda i:list_concat([x[i],i],
 list_transform(range(1,k+1),lambda j:dy[i-j]))),
 'target',dy[k+1:])::VARCHAR)::JSON AS report FROM design
), result AS MATERIALIZED (
 SELECT d,n,k,(report->>'$.coefficients[1].t_statistic')::DOUBLE AS t FROM fitted
),
-- Banerjee et al. (1993), Table 4.2, trend regression. Interpolate by
-- length of the first differences before losing rows to lagging.
grid(m,cv) AS (VALUES
 (25,[-4.38,-3.95,-3.60,-3.24,-1.14,-0.80,-0.50,-0.15]),
 (50,[-4.15,-3.80,-3.50,-3.18,-1.19,-0.87,-0.58,-0.24]),
 (100,[-4.04,-3.73,-3.45,-3.15,-1.22,-0.90,-0.62,-0.28]),
 (250,[-3.99,-3.69,-3.43,-3.13,-1.23,-0.92,-0.64,-0.31]),
 (500,[-3.98,-3.68,-3.42,-3.13,-1.24,-0.93,-0.65,-0.32]),
 (100000,[-3.96,-3.66,-3.41,-3.12,-1.25,-0.94,-0.66,-0.33])
), bounds AS (
 SELECT *,lead(m) OVER w AS next_m,lead(cv) OVER w AS next_cv FROM grid WINDOW w AS (ORDER BY m)
), limits AS (
 SELECT *, (least(100000,greatest(25,n))-m)/(next_m-m) AS weight
 FROM result CROSS JOIN bounds WHERE next_m IS NOT NULL AND (m=25 OR n>=m) AND (next_m=100000 OR n<next_m)
), knots AS (
 SELECT d,n,k,t,list_transform(range(1,9),lambda i:cv[i]+weight*(next_cv[i]-cv[i])) AS q,
 [0.01,0.025,0.05,0.10,0.90,0.95,0.975,0.99] AS p FROM limits
), bracket AS (
 SELECT *,greatest(1,least(7,len(list_filter(q,lambda v:v<=t)))) AS j FROM knots
)
SELECT d AS differences,k AS lag_order,n-k AS n_used,t AS statistic,
 CASE WHEN NOT coalesce(isfinite(t),false) THEN error('adf: invalid level statistic')
 WHEN t<q[1] THEN 0.01 WHEN t>q[8] THEN 0.99
 ELSE p[j]+(p[j+1]-p[j])*(t-q[j])/(q[j+1]-q[j]) END AS p_value,
 CASE WHEN t<q[1] THEN 'below' WHEN t>q[8] THEN 'above' ELSE 'within' END AS p_range FROM bracket;
