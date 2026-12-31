-- The score row_id indexes the caller's original input, including gaps.
CREATE OR REPLACE TEMP MACRO ml_stat_score_logit(model0,dictionary0,names0,rows0) AS TABLE
WITH encoded AS MATERIALIZED (FROM ml_stat_apply_design(dictionary0,names0,rows0)),
checked AS MATERIALIZED (
 SELECT *,model0 AS m FROM encoded WHERE CASE WHEN (model0).kind='binary-logit-v1'
 AND (model0).columns=columns AND isfinite((model0).intercept)
 AND len((model0).beta)=len(columns) AND list_count((model0).beta)=len(columns)
 AND len(list_filter((model0).beta,lambda b:NOT isfinite(b)))=0 THEN true
 ELSE error('score_logit: invalid model or column order') END
), linear AS (
 SELECT unnest(row_ids) AS row_id,m.intercept+list_inner_product(unnest(features),m.beta) AS eta FROM checked
)
SELECT row_id,eta,CASE WHEN NOT isfinite(eta) OR eta IS NULL THEN error('score_logit: nonfinite logit')
 WHEN eta>=0 THEN 1/(1+exp(-eta)) ELSE exp(eta)/(1+exp(eta)) END AS probability
FROM linear ORDER BY row_id;
