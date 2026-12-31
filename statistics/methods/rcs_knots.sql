-- Type 7 percentiles. Preserve the actual knots, including any ties merged.
CREATE OR REPLACE TEMP MACRO ml_stat__rcs_knots(values0,nk0,fixed0) AS TABLE
WITH src AS (SELECT list_sort(list_filter(values0::DOUBLE[],lambda a:a IS NOT NULL)) AS xs,
 CASE WHEN len(fixed0)>0 THEN 5 WHEN nk0 BETWEEN 3 AND 9 AND nk0=trunc(nk0) THEN nk0::INT ELSE error('rcs: expected 3..9 knots') END AS nk),
stats AS MATERIALIZED (
 SELECT *,list_sort(list_distinct(xs)) AS u,CASE WHEN nk=3 THEN .1 WHEN nk>6 THEN .025 ELSE .05 END::DOUBLE AS edge
 FROM src WHERE CASE WHEN len(fixed0)>0 OR len(xs)>=6 AND isfinite(xs[1]) AND isfinite(xs[-1]) THEN true ELSE error('rcs: need six finite values') END
), freq AS (SELECT v,count(*) AS n FROM (SELECT unnest(xs) AS v FROM stats) GROUP BY v),
flags AS (SELECT *,len(u)>nk+2 AND (SELECT max(n) FROM freq WHERE v>u[1] AND v<u[-1]) < .05*len(xs) AS eligible FROM stats),
ends AS (SELECT *,eligible AND xs[ceil(.05*len(xs))::INT]=u[1] AS lo,
 eligible AND xs[-ceil(.05*len(xs))::INT]=u[-1] AS hi FROM flags),
trimmed AS (SELECT *,nk-lo::INT-hi::INT AS m,list_filter(xs,lambda v:(NOT lo OR v>u[2]) AND (NOT hi OR v<u[-2])) AS z FROM ends),
positions AS (SELECT *,list_transform(range(m),lambda j:1+(len(z)-1)*
 CASE WHEN m=1 THEN .5 WHEN m=2 THEN .5+j*(.5-edge) ELSE edge+j*(1-2*edge)/(m-1) END) AS loc FROM trimmed),
chosen AS (SELECT *,CASE WHEN len(u)<=nk+2 THEN u[2:-2]
 ELSE list_concat(IF(lo,[u[2]],[]),list_transform(loc,lambda a,j:
 CASE WHEN len(z)<100 AND m>1 AND j=1 AND NOT lo THEN z[5]
 WHEN len(z)<100 AND m>1 AND j=m AND NOT hi THEN z[-5]
 ELSE z[floor(a)::INT]+(a-floor(a))*(z[ceil(a)::INT]-z[floor(a)::INT]) END),IF(hi,[u[-2]],[])) END AS k FROM positions)
SELECT nk AS requested,CASE WHEN len(fixed0)>0 THEN fixed0::DOUBLE[] WHEN list_unique(k)>=3 AND list_count(k)=len(k) AND isfinite(list_max(k)-list_min(k))
 THEN list_sort(list_distinct(k)) ELSE error('rcs: supply explicit distinct knots') END AS knots FROM chosen;

CREATE OR REPLACE TEMP MACRO ml_stat_rcs_knots(values0,nk0 := 5) AS TABLE
FROM ml_stat__rcs_knots(values0,nk0,[]::DOUBLE[]);
