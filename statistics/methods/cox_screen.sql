-- One unadjusted fit per numeric column. Each row is one subject.
CREATE OR REPLACE TEMP MACRO ml_stat_cox_screen(feature_names, durations, statuses, features, ties := 'breslow') AS TABLE
WITH args AS (
 SELECT feature_names::VARCHAR[] AS labels,durations::DOUBLE[] AS ts,
 statuses::DOUBLE[] AS es,features::DOUBLE[][] AS xs,ties::VARCHAR AS tie_method
), checked AS MATERIALIZED (
 SELECT * FROM args WHERE CASE
 WHEN tie_method IS NULL OR tie_method NOT IN ('breslow','efron') THEN error('cox_screen: invalid ties')
 WHEN labels IS NULL OR len(labels)=0 OR len(labels)<>len(list_distinct(labels))
 OR len(list_filter(labels,lambda v:trim(v)=''))>0 THEN error('cox_screen: invalid feature names')
 WHEN xs IS NULL OR ts IS NULL OR es IS NULL OR len(ts)=0 OR len(ts)<>len(es) OR len(xs)<>len(ts)
 OR len(list_filter(xs,lambda r:r IS NULL OR len(r)<>len(labels)))>0 THEN error('cox_screen: inconsistent dimensions')
 WHEN len(list_filter(ts,lambda t:t IS NULL OR NOT isfinite(t) OR t<=0))>0
 OR len(list_filter(es,lambda e:e IS NULL OR e NOT IN (0,1)))>0 THEN error('cox_screen: invalid survival outcome')
 -- Check once before isolating solver errors. A legacy build would otherwise fail every column.
 WHEN tie_method='efron' THEN CASE WHEN (TRY(ml_cox_summary(json_object('time',[1,1,1,1,3,3],
 'event',[1,1,1,0,0,0],'x',[[1],[1],[0],[0],[1],[0]],'ties',tie_method)::VARCHAR))::JSON->>'ties')
 IS DISTINCT FROM 'efron' THEN error('cox_screen: Efron-capable ml_cox_summary required') ELSE true END
 ELSE true END
), cols AS (
 SELECT generate_subscripts(labels,1) AS j,unnest(labels) AS covariate FROM checked
), subjects AS (
 SELECT generate_subscripts(ts,1) AS id,unnest(ts) AS t,unnest(es) AS e,unnest(xs) AS x FROM checked
), grouped AS (
 SELECT j,covariate,count(*)-count(v) AS excluded,count(v) AS n,
 countif(e=1 AND v IS NOT NULL) AS events,
 CASE WHEN count(v)=0 THEN 'all_missing' WHEN countif(NOT isfinite(v))>0 THEN 'nonfinite'
 WHEN countif(e=1 AND v IS NOT NULL)=0 THEN 'no_events' WHEN min(v)=max(v) THEN 'constant' END AS issue,
 list(t ORDER BY id) FILTER(v IS NOT NULL) AS tt,list(e ORDER BY id) FILTER(v IS NOT NULL) AS ee,
 list([v] ORDER BY id) FILTER(v IS NOT NULL) AS xx
 FROM (SELECT j,covariate,id,t,e,x[j] AS v FROM cols CROSS JOIN subjects) GROUP BY j,covariate
), payloads AS (
 SELECT *, (CASE WHEN tie_method='efron' THEN json_object('time',tt,'event',ee,'x',xx,'ties',tie_method)
 ELSE json_object('time',tt,'event',ee,'x',xx) END)::VARCHAR AS payload
 FROM grouped CROSS JOIN (SELECT tie_method FROM checked)
), fitted AS MATERIALIZED (
 SELECT j,covariate,excluded,n,events,issue,tie_method,CASE WHEN issue IS NULL THEN
 TRY(ml_cox_summary(payload)) END AS report FROM payloads
), terms AS (
 SELECT * EXCLUDE(report), (report::JSON->'$.terms[0]')::STRUCT("column" INT,beta DOUBLE,se DOUBLE,hr DOUBLE,lower DOUBLE,upper DOUBLE,p DOUBLE) AS term FROM fitted
 WHERE CASE WHEN report IS NOT NULL AND (report::JSON->>'ties') IS DISTINCT FROM tie_method
 THEN error('cox_screen: mismatched tie method') ELSE true END
)
SELECT j AS feature_id,covariate,n,events,excluded,
 coalesce(issue,CASE WHEN term IS NULL THEN 'fit_failed' ELSE 'ok' END) AS status,
 term.beta AS beta,term.se AS se,term.beta/term.se AS z,term.hr AS hr,
 term.lower AS lower95,term.upper AS upper95,term.p AS p FROM terms ORDER BY j;
