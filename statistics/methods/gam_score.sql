-- Evaluate the cubic radial terms inside the boundaries. Outside, use endpoint tangents.
CREATE OR REPLACE TEMP MACRO ml_stat_score_gam_gaussian(model0,values0) AS TABLE
WITH src AS (SELECT model0 AS m,values0::DOUBLE[] AS xs),
valid AS MATERIALIZED (
 SELECT * FROM src WHERE CASE
 WHEN m.kind IS DISTINCT FROM 'gaussian-tp-v1' OR m.knots IS NULL OR m.weights IS NULL
 OR len(m.knots) NOT BETWEEN 3 AND 512 OR len(m.weights)<>len(m.knots)
 OR list_unique(m.knots)<>len(m.knots) OR list_sort(m.knots)<>m.knots
 OR m.knots[1]<>0 OR m.knots[-1]<>1 OR m.span<=0 OR len(list_filter(
 [m.origin,m.span,m.intercept,m.linear] || m.weights,lambda v:v IS NULL OR NOT isfinite(v)))>0
 THEN error('gam: invalid model')
 WHEN xs IS NULL OR len(xs)=0 OR list_count(xs)<>len(xs) OR len(list_filter(xs,lambda v:NOT isfinite(v)))>0
 THEN error('gam: expected finite inputs') ELSE true END
), points AS (
 SELECT m,generate_subscripts(xs,1) AS row_id,(unnest(xs)-m.origin)/m.span AS z FROM valid
), scored AS MATERIALIZED (
 SELECT row_id,m.intercept+m.linear*z+list_inner_product(m.weights,list_transform(m.knots,lambda t:
 CASE WHEN z<0 THEN t*t*(t-3*z) WHEN z>1 THEN (1-t)*(1-t)*(1-t+3*(z-1))
 ELSE pow(abs(z-t),3) END)) AS prediction FROM points
)
SELECT row_id,IF(isfinite(prediction),prediction,error('gam: prediction overflow')) AS fit
FROM scored ORDER BY row_id;
