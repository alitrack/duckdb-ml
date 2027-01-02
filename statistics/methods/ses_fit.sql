-- One native fit supplies both the one-step diagnostics and compact replay state.
CREATE OR REPLACE TEMP MACRO ml_stat_fit_ses(values0, alpha0 := NULL, initial0 := NULL) AS TABLE
WITH fit AS MATERIALIZED (
 SELECT ml_ses(to_json({'observations':values0::DOUBLE[], 'alpha':alpha0::DOUBLE,
  'initial':initial0::DOUBLE})::VARCHAR)::JSON AS r
)
SELECT (r->>'n_used')::BIGINT AS n_used, (r->>'df_residual')::BIGINT AS df_residual,
 (r->>'initial')::DOUBLE AS initial_level, (r->>'sse')::DOUBLE AS sse,
 (r->>'alpha_estimated')::BOOLEAN AS alpha_estimated,
 (r->>'initial_estimated')::BOOLEAN AS initial_estimated,
 (r->'fitted')::DOUBLE[] AS fitted, (r->'residuals')::DOUBLE[] AS residuals,
 (r->'model')::STRUCT(kind VARCHAR, alpha DOUBLE, level DOUBLE, sigma2 DOUBLE) AS model
FROM fit;
