-- Natural cubic spline with df slopes and a separate regression intercept.
-- Return all knots in the order required by ml_stat_rcs_basis.
CREATE OR REPLACE TEMP MACRO ml_stat_ns_knots(values0, df0) AS TABLE
WITH sample AS (
 SELECT list_sort(list_filter(values0::DOUBLE[], lambda v: v IS NOT NULL)) AS xs
), checked AS MATERIALIZED (
 SELECT xs, len(xs)-1 AS n,
   CASE WHEN xs IS NULL OR len(xs)<3 OR NOT isfinite(xs[1]) OR NOT isfinite(xs[-1])
          OR NOT isfinite(xs[-1]-xs[1]) THEN error('ns: need finite training data')
        WHEN df0 BETWEEN 2 AND len(xs)-1 AND df0=trunc(df0) THEN df0::BIGINT
        ELSE error('ns: integer df between 2 and n-1 required') END AS d
 FROM sample
), positions AS (
 SELECT xs,d,list_transform(range(1,d),lambda i: n*(i::DOUBLE/d)) AS idx FROM checked
), interpolated AS MATERIALIZED (
 SELECT d,xs,list_prepend(xs[1],list_append(list_transform(idx,lambda p:
   IF(xs[1+floor(p)::BIGINT]=xs[1+ceil(p)::BIGINT],xs[1+floor(p)::BIGINT],
      xs[1+floor(p)::BIGINT]*(1-(p-floor(p))) + xs[1+ceil(p)::BIGINT]*(p-floor(p)))),xs[-1])) AS k
 FROM positions
)
SELECT CASE WHEN list_unique(k)=d+1 AND list_sort(k)=k AND list_unique(xs)>=d+1 THEN k
 ELSE error('ns: require distinct knots and enough unique observations') END AS knots
FROM interpolated;
