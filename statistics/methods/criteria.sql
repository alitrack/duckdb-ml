-- Consume one unmodified full-fit report. No training or extension calls.
CREATE OR REPLACE TEMP MACRO ml_stat_criteria(report0) AS (
 WITH source0 AS (SELECT report0::JSON AS j),
 fields0 AS (
  SELECT (j->>'n')::DOUBLE AS n0,(j->>'df_model')::DOUBLE AS p0,
   (j->>'df_residual')::DOUBLE AS df0,(j->>'sigma')::DOUBLE AS sigma0,
   (j->>'events')::DOUBLE AS events0,j->>'ties' AS ties0,
   (j->>'loglik')::DOUBLE AS partial0,(j->>'log_likelihood')::DOUBLE AS full0,
   (j->>'aic')::DOUBLE AS a0,(j->>'bic')::DOUBLE AS b0,
   (j->>'converged')::BOOLEAN AS converged0,
   CASE WHEN json_type(j,'$.terms')='ARRAY' THEN json_array_length(j,'$.terms')::BIGINT END AS width0,
   CASE WHEN json_type(j,'$.coefficients')='ARRAY' THEN json_array_length(j,'$.coefficients')::BIGINT END AS count0
  FROM source0
 ), classified0 AS (
  SELECT *,CASE
   WHEN partial0 IS NOT NULL AND full0 IS NULL AND sigma0 IS NULL AND ties0 IN ('breslow','efron')
    AND width0 BETWEEN 1 AND n0-1 AND events0 BETWEEN 1 AND n0 AND events0=floor(events0) AND partial0<=0 THEN 'cox'
   WHEN partial0 IS NULL AND ties0 IS NULL AND count0=p0+1 AND df0=n0-count0 AND df0>0 AND p0>=1 THEN
    CASE WHEN full0 IS NULL AND isfinite(sigma0) AND sigma0>0 AND events0 IS NULL THEN 'ols'
     WHEN full0<=0 AND sigma0 IS NULL AND converged0 AND events0 BETWEEN 1 AND n0-1 AND events0=floor(events0) THEN 'logit' END
   END AS fam0 FROM fields0
 ), likelihood0 AS (
  SELECT *,CASE fam0 WHEN 'cox' THEN width0 WHEN 'ols' THEN count0+1 ELSE count0 END AS k0,
   CASE fam0 WHEN 'cox' THEN events0 ELSE n0 END AS size0,
   CASE fam0 WHEN 'cox' THEN partial0 WHEN 'logit' THEN full0
    WHEN 'ols' THEN -0.5*n0*(ln(2*pi())+1+2*ln(sigma0)+ln(df0/n0)) END AS ll0
  FROM classified0
 ), scores0 AS (
  SELECT *, -2*ll0+2*k0 AS expected_a,-2*ll0+ln(size0)*k0 AS expected_b FROM likelihood0
 )
 SELECT CASE WHEN fam0 IS NOT NULL AND isfinite(n0) AND n0=floor(n0)
  AND isfinite(expected_a) AND isfinite(expected_b)
  AND (fam0<>'logit' OR (abs(a0-expected_a)<=1e-10*greatest(1,abs(expected_a))
    AND abs(b0-expected_b)<=1e-10*greatest(1,abs(expected_b))))
 THEN struct_pack(family:=fam0,ties:=ties0,n:=n0::BIGINT,bic_n:=size0::BIGINT,parameters:=k0,
  log_likelihood:=ll0,aic:=IF(fam0='logit',a0,expected_a),bic:=IF(fam0='logit',b0,expected_b))
 ELSE error('criteria: unsupported or inconsistent regression report') END FROM scores0
);
