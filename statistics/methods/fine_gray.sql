-- Load ml with ml_fine_gray first. One input row per subject.
CREATE OR REPLACE TEMP MACRO ml_stat__fg_report(feature_names,durations,statuses,features,target_code := 1) AS TABLE
WITH args AS (SELECT feature_names::VARCHAR[] AS labels,statuses::DOUBLE[] AS codes,target_code::DOUBLE AS cause),
raw_fit AS MATERIALIZED (
 SELECT labels,ml_fine_gray(to_json(struct_pack(
 "time":=durations::DOUBLE[],event:=CASE WHEN len(list_filter(codes,lambda v:v IS NULL OR NOT isfinite(v) OR v<0 OR v<>floor(v) OR v>2147483647))>0
 THEN error('fine_gray: invalid event code') ELSE codes::INTEGER[] END,
 target:=CASE WHEN cause IS NULL OR cause<1 OR cause>2147483647 OR cause<>floor(cause) THEN error('fine_gray: invalid target') ELSE cause::INTEGER END,
 x:=features::DOUBLE[][]))::VARCHAR)::JSON AS raw FROM args
), report AS (
 SELECT labels,raw,json_transform_strict(raw,'{"n":"BIGINT","target":"INTEGER","events":"BIGINT","competing":"BIGINT","censored":"BIGINT","loglik":"DOUBLE","lr":"DOUBLE","df":"INTEGER",
 "terms":[{"idx":"INTEGER","beta":"DOUBLE","shr":"DOUBLE","se":"DOUBLE","z":"DOUBLE","p_value":"DOUBLE","lower95":"DOUBLE","upper95":"DOUBLE","inverse_shr":"DOUBLE"}]}') AS fit FROM raw_fit
)
SELECT * FROM report WHERE CASE WHEN labels IS NULL OR len(labels)<>fit.df OR list_unique(labels)<>fit.df OR len(list_filter(labels,lambda v:trim(v)=''))>0
 THEN error('fine_gray: invalid feature names') ELSE true END;

CREATE OR REPLACE TEMP MACRO ml_stat_fine_gray(feature_names,durations,statuses,features,target_code := 1) AS TABLE
WITH expanded AS (
 SELECT labels,fit,unnest(fit.terms) AS term FROM ml_stat__fg_report(feature_names,durations,statuses,features,target_code)
)
SELECT labels[term.idx] AS covariate,term.*,fit.target,fit.n,fit.events,fit.competing,fit.censored,fit.loglik,fit.lr,fit.df
FROM expanded ORDER BY term.idx;
-- Keep the coefficient report and model tied to the same optimization.
CREATE OR REPLACE TEMP MACRO ml_stat_fit_fine_gray(feature_names,durations,statuses,features,target_code := 1) AS TABLE
SELECT fit AS report,struct_pack(kind:='fine-gray-v1',target:=fit.target,columns:=labels,
 beta:=list_transform(fit.terms,lambda term:term.beta),center:=raw.center::DOUBLE[],
 times:=raw.baseline_times::DOUBLE[],hazard:=raw.centered_subhazard::DOUBLE[],followup:=raw.followup::DOUBLE) AS model
FROM ml_stat__fg_report(feature_names,durations,statuses,features,target_code)
WHERE CASE WHEN raw.center IS NULL OR raw.baseline_times IS NULL OR raw.centered_subhazard IS NULL OR raw.followup IS NULL
 THEN error('fit_fine_gray: ml build lacks prediction fields') ELSE true END;
