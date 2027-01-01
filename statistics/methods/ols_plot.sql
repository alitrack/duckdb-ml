-- Same-fit OLS diagnostics, one row per retained observation.
CREATE OR REPLACE TEMP MACRO ml_stat_ols_plot(ids0,report0) AS TABLE
WITH parsed AS MATERIALIZED (
 SELECT ids0::BIGINT[] AS ids,from_json(report0::JSON,
 '{"n":"BIGINT","fitted":["DOUBLE"],"residuals":["DOUBLE"],"diagnostics":{"rows":[{"leverage":"DOUBLE","rstandard":"DOUBLE","rstudent":"DOUBLE","cooks_distance":"DOUBLE","dffits":"DOUBLE"}]}}') AS r
), points AS MATERIALIZED (
 SELECT unnest(ids) AS row_id,unnest(r.fitted) AS fitted,unnest(r.residuals) AS residual,
 unnest(r.diagnostics.rows) AS d FROM parsed
), checked AS MATERIALIZED (
 SELECT CASE WHEN r.n>0 AND len(ids)=r.n AND list_unique(ids)=r.n AND list_min(ids)>0 AND ids=list_sort(ids)
 AND len(r.fitted)=r.n AND len(r.residuals)=r.n AND len(r.diagnostics.rows)=r.n
 AND (SELECT bool_and(coalesce(isfinite(fitted) AND isfinite(residual) AND isfinite(d.rstandard)
 AND isfinite(d.rstudent) AND isfinite(d.dffits) AND d.leverage>=0 AND d.leverage<1
 AND isfinite(d.cooks_distance) AND d.cooks_distance>=0,false)) FROM points)
 THEN true ELSE error('ols plot: invalid row IDs or diagnostics') END AS valid FROM parsed
)
SELECT row_id,fitted,residual,d.rstandard AS rstandard,d.rstudent AS rstudent,
 d.leverage AS leverage,d.cooks_distance AS cooks_distance,d.dffits AS dffits,
 sqrt(abs(d.rstandard)) AS scale_location,
 row_number() OVER (ORDER BY d.rstandard,row_id) AS qq_rank
FROM checked LEFT JOIN points ON true WHERE valid ORDER BY row_id;
