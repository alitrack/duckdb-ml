-- Explicit level order for trend tests. Omit scores for ordinal ranks.
CREATE OR REPLACE TEMP MACRO ml_stat_trend_scores(values0,levels0,scores0 := []) AS (
 WITH spec AS (SELECT values0::VARCHAR[] AS vals,levels0::VARCHAR[] AS lev,scores0::DOUBLE[] AS sc)
 SELECT CASE WHEN len(lev)>=2 AND list_unique(lev)=len(lev) AND vals IS NOT NULL
 AND len(list_filter(lev,lambda s:trim(s)=''))=0
 AND len(list_filter(vals,lambda v:v IS NOT NULL AND NOT list_contains(lev,v)))=0
 AND (len(sc)=0 OR (len(sc)=len(lev) AND list_count(sc)=len(sc) AND list_unique(sc)>1
 AND list_bool_and(list_transform(sc,lambda v:isfinite(v)))))
 THEN list_transform(vals,lambda v:if(len(sc)=0,list_position(lev,v)::DOUBLE,sc[list_position(lev,v)]))
 ELSE error('trend scores: invalid levels, values or scores') END FROM spec
);

-- Independent stratum fits and one pooled interaction test per modifier.
CREATE OR REPLACE TEMP MACRO ml_stat_subgroup_forest(method0,modifier0,levels0,groups0,x0,event0,time0 := [],adjust0 := []) AS TABLE
WITH cfg AS MATERIALIZED (SELECT method0::VARCHAR AS meth,modifier0::VARCHAR AS label,
 levels0::VARCHAR[] AS lv,groups0::VARCHAR[] AS gg,x0::DOUBLE[] AS xx,event0::DOUBLE[] AS yy,
 time0::DOUBLE[] AS tt,adjust0::DOUBLE[][] AS zz),
valid AS MATERIALIZED (SELECT * FROM cfg WHERE CASE
 WHEN label IS NULL OR trim(label)='' OR lv IS NULL OR len(lv)<2 OR list_unique(lv)<>len(lv)
 OR len(list_filter(lv,lambda a:trim(a)=''))>0 OR len(list_filter(gg,lambda a:a IS NOT NULL AND NOT list_contains(lv,a)))>0
 THEN error('subgroup: invalid or unknown level')
 WHEN NOT coalesce(meth IN ('gaussian','poisson','quasipoisson','logit','efron','breslow') AND len(xx)>0 AND len(gg)=len(xx)
 AND len(yy)=len(xx) AND len(tt)=if(meth IN ('gaussian','poisson','quasipoisson','logit'),0,len(xx))
 AND (len(zz)=0 OR (len(zz)=len(xx) AND len(zz[1])>0 AND len(list_filter(zz,lambda r:r IS NULL OR len(r)<>len(zz[1])))=0))
 AND len(list_filter(yy,lambda a:a IS NULL OR NOT isfinite(a) OR (meth IN ('logit','efron','breslow') AND a NOT IN (0,1))
 OR (meth IN ('poisson','quasipoisson') AND (a<0 OR trunc(a)<>a))))=0
 AND len(list_filter(tt,lambda a:a IS NULL OR NOT isfinite(a) OR a<=0))=0
 AND len(list_filter(list_concat(xx,flatten(zz)),lambda a:NOT isfinite(a)))=0,false)
 THEN error('subgroup: invalid method, dimensions or data')
 WHEN meth IN ('poisson','quasipoisson') THEN CASE
 WHEN list_sum(yy)>9007199254740991 THEN error('subgroup: count total out of range')
 WHEN (ml_count_summary(meth,json_object('columns',['x'],'rows',[[0],[0],[1],[1]],'target',[1,2,3,5],
 if(meth='poisson','lr_last','f_last'),1)::VARCHAR)::JSON->>'family') IS DISTINCT FROM meth
 THEN error('subgroup: incompatible count summary') ELSE true END
 WHEN meth='gaussian' THEN CASE WHEN (ml_ols_summary(json_object('columns',['x'],'rows',[[1],[2],[3],[4]],
 'target',[1,2,4,3],'f_last',1)::VARCHAR)::JSON->>'$.f_test.df1') IS DISTINCT FROM '1'
 THEN error('subgroup: incompatible OLS') ELSE true END
 WHEN (CASE WHEN meth='logit' THEN ml_logit_summary(json_object('columns',['x'],'rows',[[0],[0],[1],[1]],
 'target',[0,1,0,1],'lr_last',1)::VARCHAR) ELSE ml_cox_summary(json_object('time',[1,1,1,1,3,3],
 'event',[1,1,1,0,0,0],'x',[[1],[1],[0],[0],[1],[0]],'ties',meth,'lr_last',1)::VARCHAR) END::JSON->>'$.lr_test.df')
 IS DISTINCT FROM '1' THEN error('subgroup: incompatible ml') ELSE true END),
cohort AS MATERIALIZED (SELECT *,list_filter(range(1,len(xx)+1),lambda i:xx[i] IS NOT NULL AND gg[i] IS NOT NULL
 AND (len(zz)=0 OR list_count(zz[i])=len(zz[i]))) AS ids FROM valid),
blocks AS (SELECT *,j=-1 AS joint,list_filter(ids,lambda i:j<=0 OR gg[i]=lv[j]) AS rid
 FROM cohort,range(-1,len(lv)+1) r(j)),
arrays AS (SELECT *,len(rid) AS n,list_select(yy,rid) AS y,
 list_transform(rid,lambda i:list_concat([xx[i]],zz[i],
 IF(joint,list_transform(lv[2:],lambda g:(gg[i]=g)::DOUBLE),[]),
 IF(joint,list_transform(lv[2:],lambda g:IF(gg[i]=g,xx[i],0)),[]))) AS rows1 FROM blocks),
design AS (SELECT *,IF(meth='gaussian',NULL,coalesce(list_sum(y),0)::BIGINT) AS events,
 CASE WHEN n=0 THEN 'empty' WHEN joint AND list_unique(list_select(gg,rid))<>len(lv) THEN 'empty_level'
 WHEN list_unique(list_select(xx,rid))<2 THEN 'constant_exposure'
 WHEN IF(meth='gaussian',list_unique(y)<2,list_sum(y)=0 OR (meth='logit' AND list_sum(y)=n)) THEN 'no_outcome_variation' END AS issue FROM arrays),
requests AS MATERIALIZED (SELECT *,CASE WHEN meth IN ('logit','gaussian','poisson','quasipoisson') THEN json_object('columns',
 list_transform(range(len(rows1[1])),lambda k:'v'||k::VARCHAR),'rows',rows1,'target',y)
 ELSE json_object('time',list_select(tt,rid),'event',y,'x',rows1,'ties',meth) END AS req FROM design),
payloads AS MATERIALIZED (SELECT *,IF(joint,json_merge_patch(req,json_object(if(meth IN ('gaussian','quasipoisson'),'f_last','lr_last'),len(lv)-1)),req)::VARCHAR AS payload FROM requests),
reports AS MATERIALIZED (SELECT *,CASE WHEN issue IS NULL THEN CASE WHEN meth IN ('poisson','quasipoisson') THEN TRY(ml_count_summary(meth,payload))
 WHEN meth='gaussian' THEN TRY(ml_ols_summary(payload)) WHEN meth='logit' THEN TRY(ml_logit_summary(payload))
 ELSE TRY(ml_cox_summary(payload)) END END::JSON AS rep FROM payloads),
parsed AS MATERIALIZED (SELECT *,coalesce(issue,IF(rep IS NULL,'fit_failed','ok')) AS state,
 IF(meth IN ('logit','gaussian','poisson','quasipoisson'),rep->'$.coefficients[1]',rep->'$.terms[0]') AS term,
 IF(meth IN ('gaussian','quasipoisson'),rep->'f_test',rep->'lr_test') AS lr FROM reports
 WHERE CASE WHEN rep IS NOT NULL AND ((rep->>'n')::INT IS DISTINCT FROM n OR (meth IN ('efron','breslow') AND (rep->>'ties') IS DISTINCT FROM meth)
 OR (meth IN ('poisson','quasipoisson') AND (rep->>'family') IS DISTINCT FROM meth)
 OR (joint AND meth IN ('gaussian','quasipoisson') AND ((rep->>'$.f_test.df1')::INT IS DISTINCT FROM len(lv)-1 OR (rep->>'$.f_test.p') IS NULL))
 OR (joint AND meth NOT IN ('gaussian','quasipoisson') AND ((rep->>'$.lr_test.df')::INT IS DISTINCT FROM len(lv)-1 OR (rep->>'$.lr_test.p') IS NULL)))
 THEN error('subgroup: incompatible report') ELSE true END),
effects AS (SELECT j AS row_id,label AS modifier,lv[j] AS category,meth AS method,n,events,len(xx)-len(ids) AS excluded,
 state AS status,CASE meth WHEN 'gaussian' THEN 'Beta' WHEN 'logit' THEN 'OR' WHEN 'poisson' THEN 'MR' WHEN 'quasipoisson' THEN 'MR' ELSE 'HR' END AS measure,
 coalesce(term->>'estimate',term->>'beta')::DOUBLE AS beta,coalesce(term->>'std_error',term->>'se')::DOUBLE AS se,
 coalesce(term->>'odds_ratio',term->>'hr',term->>'mean_ratio')::DOUBLE AS ratio,coalesce(term->>'or_low',term->>'lower',term->>'conf_low')::DOUBLE AS lower95,
 coalesce(term->>'or_high',term->>'upper',term->>'conf_high')::DOUBLE AS upper95,coalesce(term->>'p_value',term->>'p')::DOUBLE AS p
 FROM parsed WHERE NOT joint)
SELECT * FROM effects CROSS JOIN (SELECT state AS interaction_status,coalesce(lr->>'df',lr->>'df1')::INT AS interaction_df,
 (lr->>'chisq')::DOUBLE AS interaction_chisq,(lr->>'p')::DOUBLE AS interaction_p,
 (lr->>'statistic')::DOUBLE AS interaction_f,(lr->>'df2')::INT AS interaction_df2 FROM parsed WHERE joint) ORDER BY row_id;
