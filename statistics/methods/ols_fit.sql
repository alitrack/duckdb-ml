-- Requires design.sql and ml_ols_diagnostics supporting f_last.
CREATE OR REPLACE TEMP MACRO ml_stat_fit_ols(names0,levels0,rows0,outcomes0,pairs0 := [],gvif0 := false) AS TABLE
WITH encoded AS MATERIALIZED (FROM ml_stat_fit_design(names0,levels0,rows0,pairs0)),
aligned AS MATERIALIZED (
 SELECT *,len(list_filter(term_map,lambda t:t.block_id=term_map[-1].block_id)) AS width0,
 CASE WHEN outcomes0 IS NULL OR len(outcomes0) IS DISTINCT FROM len(rows0)
 THEN error('ols: outcome length') ELSE list_select(outcomes0::DOUBLE[],row_ids) END AS y
 FROM encoded
), fitted AS MATERIALIZED (
 SELECT *,CASE WHEN list_count(y)<>len(y) OR len(list_filter(y,lambda v:NOT isfinite(v)))>0
 THEN error('ols: expected finite outcomes')
 ELSE ml_ols_diagnostics(json_merge_patch(json_object('columns',columns,'rows',features,'target',y,'f_last',width0),
 CASE WHEN gvif0 THEN json_object('gvif_blocks',list_transform(term_map,lambda t:t.block_id))
 ELSE json_object() END)::VARCHAR)::JSON END AS result
 FROM aligned
), parsed AS MATERIALIZED (
 SELECT *,result->'report' AS report,(result->'$.interval_model.geometry')::STRUCT(
 n BIGINT,sigma DOUBLE,means DOUBLE[],scales DOUBLE[],factors DOUBLE[]) AS g,
 (result->'$.report.coefficients')::STRUCT(term VARCHAR[],estimate DOUBLE,std_error DOUBLE,
 conf_low DOUBLE,conf_high DOUBLE,t_statistic DOUBLE,p_value DOUBLE,vif DOUBLE)[] AS estimates,
 (result->'$.report.f_test')::STRUCT(df1 INTEGER,df2 INTEGER,statistic DOUBLE,p DOUBLE) AS block_f,
 (result->>'$.report.critical_95')::DOUBLE AS critical,len(columns) AS p0 FROM fitted
)
SELECT dictionary,row_ids,excluded_ids,term_map,report,estimates,term_map[-1].block_id AS tested_block,block_f,
 CASE WHEN (result->>'$.interval_model.version')::INT=1 AND g.n=len(y) AND block_f.df1=width0
 AND block_f.df2=g.n-p0-1 AND block_f.p BETWEEN 0 AND 1 AND isfinite(block_f.statistic) AND block_f.statistic>=0
 AND len(estimates)=p0+1 AND estimates[1].term=[] AND isfinite(critical) AND critical>0
 AND list_transform(estimates[2:],lambda c:c.term)=list_transform(columns,lambda v:[v])
 AND len(g.factors)=p0*p0 AND len(g.means)=p0 AND len(g.scales)=p0
 THEN struct_pack(kind:='ols-interval-v1',columns:=columns,intercept:=estimates[1].estimate,
 beta:=list_transform(estimates[2:],lambda c:c.estimate),critical:=critical,geometry:=g)
 ELSE error('ols: incompatible report') END AS model FROM parsed;