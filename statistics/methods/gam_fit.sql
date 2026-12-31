CREATE OR REPLACE TEMP MACRO ml_stat_fit_gam_gaussian(x0,y0,k0 := 10) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('x',x0,'y',y0,'k',k0)::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'k')::INT AS k,(r->>'edf')::DOUBLE AS edf,
 (r->>'gcv')::DOUBLE AS gcv,(r->'model')::STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,
 knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE) AS model FROM fitted;
