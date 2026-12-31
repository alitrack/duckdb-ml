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

-- Opt in to the larger report. One native call for all requested points.
CREATE OR REPLACE TEMP MACRO ml_stat_infer_gam_gaussian(x0,y0,grid0,k0 := 10) AS TABLE
WITH computed AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('x',x0,'y',y0,'k',k0,'at',grid0)::VARCHAR)::JSON AS r
), parsed AS (
 SELECT r, CASE WHEN (r->'inference') IS NULL THEN error('gam: missing inference, check grid and extension version')
 ELSE (r->'inference')::STRUCT(intercept STRUCT(estimate DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE),
 t DOUBLE,p DOUBLE,smooth_p DOUBLE,smooth_ref_df DOUBLE,basis_f DOUBLE,basis_p DOUBLE,df1 DOUBLE,df2 DOUBLE,
 points STRUCT(x DOUBLE,estimate DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE)[]) END AS info FROM computed
)
SELECT (r->>'n')::BIGINT AS n,(r->>'k')::INT AS k,(r->>'edf')::DOUBLE AS edf,
 (r->>'gcv')::DOUBLE AS gcv,(r->'model')::STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,
 knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE) AS model,info.* FROM parsed;

CREATE OR REPLACE TEMP MACRO ml_stat_fit_weighted_gam_gaussian(x0,y0,weights0,k0 := 10) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('x',x0,'y',y0,'k',k0,'weights',
   IF(weights0 IS NULL,error('gam: missing weights'),weights0))::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'k')::INT AS k,(r->>'edf')::DOUBLE AS edf,
 (r->>'gcv')::DOUBLE AS gcv,(r->'model')::STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,
 knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE) AS model,
 n-edf AS residual_df,edf-1 AS smooth_edf,(r->>'scale_est')::DOUBLE AS scale_est,
 (r->>'adjusted_r_squared')::DOUBLE AS adjusted_r_squared,
 (r->>'deviance_explained')::DOUBLE AS deviance_explained FROM fitted;

CREATE OR REPLACE TEMP MACRO ml_stat_fit_adjusted_gam_gaussian(x0,y0,rows0,names0,k0 := 10,weights0 := NULL) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('x',x0,'y',y0,'k',k0,'weights',weights0,
 'covariates',IF(rows0 IS NULL,error('gam: missing covariates'),rows0),'names',names0)::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'k')::INT AS k,(r->>'edf')::DOUBLE AS edf,
 (r->>'gcv')::DOUBLE AS gcv,CASE WHEN (r->>'parametric_intercept') IS NULL THEN error('gam: missing covariates')
 ELSE (r->'model')::STRUCT(kind VARCHAR,names VARCHAR[],coefficients DOUBLE[],
 smooth STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE)) END AS model,
 (r->>'parametric_intercept')::DOUBLE AS parametric_intercept,
 n-edf AS residual_df,edf-1-len((r->'model'->'names')::VARCHAR[]) AS smooth_edf,(r->>'scale_est')::DOUBLE AS scale_est,
 (r->>'adjusted_r_squared')::DOUBLE AS adjusted_r_squared,
 (r->>'deviance_explained')::DOUBLE AS deviance_explained FROM fitted;

CREATE OR REPLACE TEMP MACRO ml_stat_infer_adjusted_gam_gaussian(x0,y0,rows0,names0,grid0,newrows0,newnames0,k0 := 10,weights0 := NULL) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('x',x0,'y',y0,'k',k0,'weights',weights0,
 'evaluate',json_object('x',grid0,'rows',newrows0,'names',newnames0),
 'covariates',IF(rows0 IS NULL,error('gam: missing covariates'),rows0),'names',names0)::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'k')::INT AS k,(r->>'edf')::DOUBLE AS edf,
 (r->>'gcv')::DOUBLE AS gcv,CASE WHEN (r->>'parametric_intercept') IS NULL THEN error('gam: missing covariates')
 ELSE (r->'model')::STRUCT(kind VARCHAR,names VARCHAR[],coefficients DOUBLE[],
 smooth STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE)) END AS model,
 (r->>'parametric_intercept')::DOUBLE AS parametric_intercept,
 n-edf AS residual_df,edf-1-len((r->'model'->'names')::VARCHAR[]) AS smooth_edf,(r->>'scale_est')::DOUBLE AS scale_est,
 (r->>'adjusted_r_squared')::DOUBLE AS adjusted_r_squared,
 (r->>'deviance_explained')::DOUBLE AS deviance_explained,
 (r->'parameters')::STRUCT(term VARCHAR,estimate DOUBLE,se DOUBLE,t DOUBLE,p DOUBLE,lower DOUBLE,upper DOUBLE)[] AS parameters,
 (r->'points')::STRUCT(x DOUBLE,estimate DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE)[] AS points,
 (r->>'smooth_ref_df')::DOUBLE AS smooth_ref_df,(r->>'smooth_f_low')::DOUBLE AS smooth_f_low,
 (r->>'smooth_f_high')::DOUBLE AS smooth_f_high,
 coalesce((r->>'smooth_p')::DOUBLE,error('gam: adjusted smooth test requires a current build')) AS smooth_p FROM fitted;

CREATE OR REPLACE TEMP MACRO ml_stat_fit_additive_gam_gaussian(rows0,y0,names0,dims0,weights0 := NULL) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('rows',rows0,'names',names0,'smooths',dims0,'y',y0,'weights',weights0)::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'edf')::DOUBLE AS edf,(r->>'gcv')::DOUBLE AS gcv,
 (r->'smooth_edf')::DOUBLE[] AS smooth_edf,(r->'model')::STRUCT(kind VARCHAR,names VARCHAR[],intercept DOUBLE,
 terms STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE)[],
 coefficients DOUBLE[]) AS model FROM fitted;

CREATE OR REPLACE TEMP MACRO ml_stat_infer_additive_gam_gaussian(rows0,y0,names0,dims0,newrows0,newnames0,weights0 := NULL) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('rows',rows0,'names',names0,'smooths',dims0,'y',y0,'weights',weights0,
 'evaluate',json_object('rows',newrows0,'names',newnames0))::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'edf')::DOUBLE AS edf,(r->>'gcv')::DOUBLE AS gcv,
 (r->'smooth_edf')::DOUBLE[] AS smooth_edf,(r->'model')::STRUCT(kind VARCHAR,names VARCHAR[],intercept DOUBLE,
 terms STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE)[],
 coefficients DOUBLE[]) AS model,
 (r->>'scale_est')::DOUBLE AS scale_est,(r->>'residual_df')::DOUBLE AS residual_df,
 (r->'tests')::STRUCT(term VARCHAR,edf DOUBLE,ref_df DOUBLE,f_low DOUBLE,f_high DOUBLE,p DOUBLE)[] AS tests,
 (r->'points')::STRUCT(estimate DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE)[] AS points FROM fitted;
