-- Materialize once. Both output tables consume the same fitted diagnostic.
CREATE OR REPLACE TEMP MACRO ml_stat_cox_ph(feature_names, durations, statuses, features, axis_name := 'km') AS TABLE
WITH inputs AS (SELECT feature_names::VARCHAR[] AS cols, features::DOUBLE[][] AS xs),
fit AS MATERIALIZED (
 SELECT cols,ml_cox_zph(json_object('time',durations,'event',statuses,'x',xs,'transform',axis_name)::VARCHAR)::JSON AS result
 FROM inputs WHERE CASE WHEN cols IS NULL OR len(cols)=0 OR len(cols)<>len(list_distinct(cols))
 OR len(list_filter(cols,lambda s:trim(s)='' OR upper(s)='GLOBAL'))>0
 OR xs IS NULL OR len(xs)=0 OR len(list_filter(xs,lambda r:r IS NULL OR len(r)<>len(cols)))>0
 THEN error('cox_ph: invalid dimensions or feature names') ELSE true END
)
SELECT result->'report' AS report, result->>'transform' AS time_transform,
 (result->'var')::DOUBLE[][] AS variance,
 list_append(list_transform((result->'tests')::JSON[],lambda v:
 struct_pack(covariate:=cols[(v->>'column')::INT],chisq:=(v->>'chisq')::DOUBLE,df:=(v->>'df')::INT,p:=(v->>'p')::DOUBLE)),
 struct_pack(covariate:='GLOBAL',chisq:=(result->>'$.global.chisq')::DOUBLE,df:=(result->>'$.global.df')::INT,p:=(result->>'$.global.p')::DOUBLE)) AS tests,
 (result->'residuals')::STRUCT(row_id BIGINT,time_raw DOUBLE,"time" DOUBLE,raw DOUBLE[],scaled DOUBLE[])[] AS residuals
FROM fit;
