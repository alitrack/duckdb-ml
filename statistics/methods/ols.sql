-- One predictor, with intercept. Inputs are paired lists in row order.
-- Non-finite values are excluded before the regression aggregates so a bad input can never abort the engine variance computation (DuckDB VARPOP) instead of hitting the guard; a constant predictor is compared with IS NOT DISTINCT FROM so a NaN run also fails the varying-predictor check.
CREATE OR REPLACE TEMP MACRO ml_stat_fit_simple(xs, ys) AS TABLE
WITH pairs AS (SELECT unnest(xs) AS x, unnest(ys) AS y),
fit AS (SELECT count(*) AS n,
               regr_slope(y,x) FILTER (WHERE isfinite(x) AND isfinite(y)) AS slope,
               regr_intercept(y,x) FILTER (WHERE isfinite(x) AND isfinite(y)) AS intercept,
               count(*) FILTER (WHERE isfinite(x) AND isfinite(y)) AS valid,
               min(x) AS lo, max(x) AS hi FROM pairs)
SELECT 'simple-ols-v1' AS kind, n, intercept, slope FROM fit
WHERE CASE WHEN n < 3 OR n <> valid OR lo IS NOT DISTINCT FROM hi
             OR NOT coalesce(isfinite(slope) AND isfinite(intercept), false)
           THEN error('expected at least three finite pairs and a varying predictor')
           ELSE true END;

CREATE OR REPLACE TEMP MACRO ml_stat_score_simple(kind, b0, b1, x) AS
  CASE WHEN kind IS DISTINCT FROM 'simple-ols-v1'
         OR NOT coalesce(isfinite(x) AND isfinite(b0) AND isfinite(b1), false)
       THEN error('invalid model or prediction')
       WHEN NOT coalesce(isfinite(x * b1), false)
       THEN error('prediction overflow')
       WHEN NOT coalesce(isfinite(b0 + x * b1), false)
       THEN error('prediction overflow')
       ELSE b0 + x * b1 END;
