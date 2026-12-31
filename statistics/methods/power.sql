-- Explicit numeric powers for regression. No formula parsing or dynamic SQL.
CREATE OR REPLACE TEMP MACRO ml_stat_power_basis(variable0,exponents0,values0) AS TABLE
WITH raw AS (
 SELECT variable0::VARCHAR AS nm,exponents0::DOUBLE[] AS ps,values0::DOUBLE[] AS xs
), checked AS MATERIALIZED (
 SELECT * FROM raw WHERE CASE
 WHEN nm IS NULL OR trim(nm)='' OR xs IS NULL OR len(xs)=0 THEN error('power: invalid input')
 WHEN ps IS NULL OR len(ps)=0 OR list_unique(ps)<>len(ps)
      OR len(list_filter(ps,lambda p:NOT isfinite(p)))>0 THEN error('power: invalid exponents')
 WHEN len(list_filter(xs,lambda x:NOT isfinite(x)))>0 THEN error('power: nonfinite input')
 ELSE true END
), expanded AS MATERIALIZED (
 SELECT nm,ps,list_transform(xs,lambda x:list_transform(ps,lambda p:
   IF(p=0,1.0::DOUBLE,pow(x,p)))) AS xx FROM checked
)
SELECT nm AS variable,ps AS exponents,
 list_transform(ps,lambda p:'power-v1:'||nm||':'||p::VARCHAR) AS names,
 list_transform(ps,lambda p:[]::VARCHAR[]) AS levels,xx AS features
FROM expanded WHERE CASE WHEN len(list_filter(flatten(xx),lambda v:NOT isfinite(v)))>0
 THEN error('power: nonfinite result (domain or overflow)') ELSE true END;
