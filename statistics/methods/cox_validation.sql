-- Cox with a fixed design. Replicate zero must fit without error.
CREATE OR REPLACE TEMP MACRO ml_stat__cox_resample_fits(durations,statuses,features,repeats,seed,ties := 'breslow') AS TABLE
WITH inputs AS MATERIALIZED (
 SELECT durations::DOUBLE[] AS full_t,statuses::DOUBLE[] AS full_e,features::DOUBLE[][] AS full_x, ties::VARCHAR AS tie_method
), checked AS MATERIALIZED (
 SELECT * FROM inputs WHERE CASE WHEN tie_method IS NULL OR tie_method NOT IN ('breslow','efron')
 THEN error('cox bootstrap: ties must be breslow or efron') WHEN full_e IS NULL OR full_x IS NULL OR len(full_t)<>len(full_e)
 OR len(full_t)<>len(full_x) THEN error('cox bootstrap: inconsistent dimensions') ELSE true END
), draws AS MATERIALIZED (
 SELECT replicate,list(full_t[subject_id] ORDER BY position_id) AS bt,
 list(full_e[subject_id] ORDER BY position_id) AS be,list(full_x[subject_id] ORDER BY position_id) AS bx
 FROM ml_stat_bootstrap_rows(len(durations),repeats,seed) CROSS JOIN checked GROUP BY replicate
), payloads AS (
 SELECT *, (CASE WHEN tie_method='efron' THEN json_object('time',bt,'event',be,'x',bx,'ties',tie_method)
 ELSE json_object('time',bt,'event',be,'x',bx) END)::VARCHAR AS payload
 FROM draws CROSS JOIN (SELECT tie_method FROM checked)
), fits AS MATERIALIZED (
 SELECT * EXCLUDE(payload),CASE WHEN replicate=0 THEN ml_cox_summary(payload)
 ELSE TRY(ml_cox_summary(payload)) END AS report FROM payloads
), coefficients AS MATERIALIZED (
 SELECT * EXCLUDE(report),CASE WHEN (replicate=0 OR report IS NOT NULL)
 AND (report::JSON->>'ties') IS DISTINCT FROM tie_method THEN error('cox bootstrap: mismatched tie method')
 ELSE (report::JSON->'$.terms[*].beta')::DOUBLE[] END AS beta FROM fits
)
SELECT coefficients.*,full_t,full_e,full_x FROM coefficients CROSS JOIN checked;

CREATE OR REPLACE TEMP MACRO ml_stat_cox_bootstrap_runs(durations,statuses,features,repeats := 200,seed := 42,ties := 'breslow') AS TABLE
WITH fits AS MATERIALIZED (FROM ml_stat__cox_resample_fits(durations,statuses,features,repeats,seed,ties)),
scores AS MATERIALIZED (
 SELECT replicate,beta,
 (ml_concordance(json_object('time',bt,'event',be,'score',list_transform(bx,lambda v:list_inner_product(v,beta)),'direction','risk')::VARCHAR)::JSON->>'c_index')::DOUBLE AS training_c,
 (ml_concordance(json_object('time',full_t,'event',full_e,'score',list_transform(full_x,lambda v:list_inner_product(v,beta)),'direction','risk')::VARCHAR)::JSON->>'c_index')::DOUBLE AS original_c
 FROM fits WHERE beta IS NOT NULL
)
SELECT f.replicate,s.beta,training_c,original_c,training_c-original_c AS optimism,
 CASE WHEN s.beta IS NULL THEN 'fit_failed' WHEN training_c IS NULL OR original_c IS NULL THEN 'no_pairs'
 ELSE 'ok' END AS status FROM fits f LEFT JOIN scores s USING(replicate) ORDER BY replicate;

CREATE OR REPLACE TEMP MACRO ml_stat_validate_cox(durations,statuses,features,repeats := 200,seed := 42,ties := 'breslow') AS TABLE
WITH results AS MATERIALIZED (FROM ml_stat_cox_bootstrap_runs(durations,statuses,features,repeats,seed,ties)),
summary AS (
 SELECT max(original_c) FILTER(replicate=0) AS apparent,countif(replicate>0) AS requested,
 countif(replicate>0 AND status='ok') AS valid,countif(replicate>0 AND status='fit_failed') AS fit_failed,
 countif(replicate>0 AND status='no_pairs') AS no_pairs,avg(optimism) FILTER(replicate>0) AS mean_optimism FROM results
)
SELECT *,IF(valid>=100,apparent-mean_optimism,NULL) AS corrected_c FROM summary;
