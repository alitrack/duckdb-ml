-- Treatment coding in declared order. A non-first reference is allowed.
CREATE OR REPLACE TEMP MACRO ml_stat_cox_factor(variable, categories, level_order, ref_level, durations, statuses,
 adjust := [], ties := 'breslow') AS TABLE
WITH inputs AS MATERIALIZED (
 SELECT variable::VARCHAR AS label,categories::VARCHAR[] AS cats,level_order::VARCHAR[] AS lv,
 ref_level::VARCHAR AS ref,durations::DOUBLE[] AS ts,statuses::DOUBLE[] AS es,
 adjust::DOUBLE[][] AS ax,ties::VARCHAR AS method
), checked AS MATERIALIZED (
 SELECT *,list_filter(lv,lambda v:v<>ref) AS contrasts FROM inputs WHERE CASE
 WHEN label IS NULL OR trim(label)='' OR lv IS NULL OR len(lv)<2 OR len(lv)<>len(list_distinct(lv))
 OR len(list_filter(lv,lambda v:trim(v)=''))>0 OR ref IS NULL OR NOT list_contains(lv,ref)
 THEN error('cox_factor: invalid levels or reference')
 WHEN method IS NULL OR method NOT IN ('breslow','efron') THEN error('cox_factor: invalid ties')
 WHEN cats IS NULL OR ts IS NULL OR es IS NULL OR ax IS NULL OR len(ts)=0 OR len(ts)<>len(es)
 OR len(ts)<>len(cats) OR (len(ax)>0 AND len(ax)<>len(ts))
 OR len(list_filter(ax,lambda r:r IS NULL OR len(r)=0 OR len(r)<>len(ax[1])))>0
 THEN error('cox_factor: inconsistent dimensions')
 WHEN len(list_filter(ts,lambda t:t IS NULL OR NOT isfinite(t) OR t<=0))>0
 OR len(list_filter(es,lambda e:e IS NULL OR e NOT IN (0,1)))>0
 THEN error('cox_factor: invalid outcome')
 WHEN len(list_filter(cats,lambda v:v IS NOT NULL AND NOT list_contains(lv,v)))>0
 THEN error('cox_factor: unknown level')
 WHEN len(list_filter(flatten(ax),lambda v:NOT isfinite(v)))>0 THEN error('cox_factor: nonfinite adjustment')
 ELSE true END
), persons AS MATERIALIZED (
 SELECT i,cats[i] AS g,ts[i] AS t,es[i] AS e,
 list_concat(ax[i],list_transform(contrasts,lambda v:(v=cats[i])::DOUBLE)) AS x
 FROM checked,range(1,len(ts)+1) r(i)
 WHERE cats[i] IS NOT NULL AND (len(ax)=0 OR list_count(ax[i])=len(ax[i]))
), design AS (
 SELECT list(t ORDER BY i) AS tt,list(e ORDER BY i) AS ee,list(x ORDER BY i) AS xx,
 count(DISTINCT g) AS observed,count(*) AS n FROM persons
), fitted AS MATERIALIZED (
 SELECT label,lv,ref,contrasts,method,n,len(ts)-n AS excluded,coalesce(len(ax[1]),0) AS offset0,
 CASE WHEN observed<>len(lv) THEN error('cox_factor: empty level after exclusions')
 ELSE ml_cox_summary(json_object('time',tt,'event',ee,'x',xx,'ties',method,
 'lr_last',len(contrasts))::VARCHAR)::JSON END AS rep FROM design CROSS JOIN checked
), levels AS (
 SELECT *,unnest(lv) AS category,generate_subscripts(lv,1) AS level_id FROM fitted
 WHERE CASE WHEN (rep->>'ties') IS DISTINCT FROM method
 OR (rep->>'$.lr_test.df')::INT IS DISTINCT FROM len(contrasts)
 OR (rep->>'$.lr_test.p') IS NULL THEN error('cox_factor: incompatible ml report') ELSE true END
), estimates AS (
 SELECT *,category=ref AS is_reference,
 (rep->'terms')->((offset0+list_position(contrasts,category)-1)::INT) AS term FROM levels
), counts AS (
 SELECT g,count(*) AS level_n,countif(e=1) AS level_events FROM persons GROUP BY g
)
SELECT label AS variable_name,level_id,category,ref AS reference_level,is_reference,
 n,excluded,level_n,level_events,method AS ties_method,
 IF(is_reference,1.0,(term->>'hr')::DOUBLE) AS hr,
 (term->>'lower')::DOUBLE AS lower95,(term->>'upper')::DOUBLE AS upper95,(term->>'p')::DOUBLE AS p,
 (rep->>'$.lr_test.chisq')::DOUBLE AS lr_chisq,(rep->>'$.lr_test.df')::INT AS lr_df,
 (rep->>'$.lr_test.p')::DOUBLE AS overall_p
FROM estimates JOIN counts ON category=g ORDER BY level_id;
