CREATE OR REPLACE TEMP MACRO ml_stat_fit_gam_gaussian(x0,y0,k0 := 10) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('x',x0,'y',y0,'k',k0)::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'k')::INT AS k,(r->>'edf')::DOUBLE AS edf,
 (r->>'gcv')::DOUBLE AS gcv,(r->'model')::STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,
 knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE) AS model FROM fitted;

-- Gaussian identity link, unit weights. GCV = n * RSS / (n - edf)^2.
CREATE OR REPLACE TEMP MACRO ml_stat_summary_gam_gaussian(x0,y0,k0 := 10) AS TABLE
WITH sample_gam AS MATERIALIZED (SELECT x0 AS xx, y0::DOUBLE[] AS yy, k0 AS basis_size),
report_gam AS MATERIALIZED (
 SELECT f.*, f.n-f.edf AS residual_df, f.edf-1 AS smooth_edf,
        list_var_samp(yy) AS response_variance
 FROM sample_gam, LATERAL ml_stat_fit_gam_gaussian(xx,yy,basis_size) f
), scaled_gam AS (
 SELECT *, gcv*(residual_df/n) AS scale_est FROM report_gam
)
SELECT * EXCLUDE(response_variance),
 1-scale_est/nullif(response_variance,0) AS adjusted_r_squared,
 1-(scale_est/nullif(response_variance,0))*(residual_df/(n-1)) AS deviance_explained
FROM scaled_gam;
