-- Load design.sql and a trusted ml build first. Test the final term as one block.
CREATE OR REPLACE TEMP MACRO ml_stat_fit_logit(names0,levels0,rows0,outcomes0,pairs0 := [],gvif0 := false) AS TABLE
WITH encoded AS MATERIALIZED (FROM ml_stat_fit_design(names0,levels0,rows0,pairs0)),
aligned AS MATERIALIZED (
 SELECT *,len(list_filter(term_map,lambda t:t.block_id=term_map[-1].block_id)) AS width0,
 CASE WHEN len(outcomes0) IS DISTINCT FROM len(rows0) OR outcomes0 IS NULL
 THEN error('logit: outcome length') ELSE list_select(outcomes0::DOUBLE[],row_ids) END AS y
 FROM encoded
), fitted AS MATERIALIZED (
 SELECT *,CASE WHEN list_count(y)<>len(y) OR len(list_filter(y,lambda v:v NOT IN (0,1)))>0
 THEN error('logit: expected complete binary outcomes')
 ELSE ml_logit_summary(json_merge_patch(json_object('columns',columns,'rows',features,'target',y,'lr_last',width0),
 CASE WHEN gvif0 THEN json_object('gvif_blocks',list_transform(term_map,lambda t:t.block_id))
 ELSE json_object() END)::VARCHAR)::JSON END AS report
 FROM aligned
), parsed AS MATERIALIZED (
 SELECT *, (report->'coefficients')::STRUCT(term VARCHAR[],estimate DOUBLE,std_error DOUBLE,
 conf_low DOUBLE,conf_high DOUBLE,wald_chi2 DOUBLE,z_statistic DOUBLE,p_value DOUBLE,odds_ratio DOUBLE,or_low DOUBLE,or_high DOUBLE)[] AS estimates,
 (report->'lr_test')::STRUCT(df INTEGER,chisq DOUBLE,p DOUBLE,reduced_loglik DOUBLE) AS lr
 FROM fitted
)
SELECT dictionary,row_ids,excluded_ids,term_map,report,estimates,term_map[-1].block_id AS tested_block,lr,
 CASE WHEN (report->>'converged')::BOOLEAN AND (report->>'n')::BIGINT=len(y)
 AND lr.df=width0 AND lr.p BETWEEN 0 AND 1 AND isfinite(lr.chisq) AND lr.chisq>=0
 AND len(estimates)=len(columns)+1 AND estimates[1].term=[]
 AND list_transform(estimates[2:],lambda c:c.term)=list_transform(columns,lambda v:[v])
 AND len(list_filter(estimates,lambda c:c.estimate IS NULL OR NOT isfinite(c.estimate)))=0
 THEN struct_pack(kind:='binary-logit-v1',columns:=columns,intercept:=estimates[1].estimate,
 beta:=list_transform(estimates[2:],lambda c:c.estimate)) ELSE error('logit: incompatible report') END AS model
FROM parsed;