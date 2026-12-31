-- Pointwise Wald intervals for a contrast to a fixed reference exposure.
CREATE OR REPLACE TEMP MACRO ml_stat_rcs_curve(model0,knots0,ref0,grid0) AS TABLE
WITH basis AS MATERIALIZED (FROM ml_stat_rcs_basis('exposure',knots0,list_prepend(ref0::DOUBLE,grid0::DOUBLE[]))),
params AS (SELECT *,model0 AS m,len(names) AS w FROM basis),
checked AS MATERIALIZED (SELECT * FROM params WHERE CASE WHEN m.kind='rcs-ratio-v1'
 AND m.method IN ('logit','efron','breslow') AND names=m.inputs AND len(m.beta)=w AND len(m.cov)=w
 AND len(list_filter(m.cov,lambda r:r IS NULL OR len(r)<>w))=0
 AND len(list_filter(list_concat(m.beta,flatten(m.cov)),lambda a:a IS NULL OR NOT isfinite(a)))=0
 AND len(features)>1 AND list_count(list_transform(features,lambda r:r[1]))=len(features)
 THEN true ELSE error('rcs_curve: invalid model, knots or grid') END),
rows0 AS (SELECT m,features[1][1] AS reference_value,i-1 AS point_id,features[i][1] AS exposure,
 list_transform(range(1,w+1),lambda j:features[i][j]-features[1][j]) AS delta
 FROM checked,range(2,len(features)+1) r(i)),
calc AS (SELECT *,list_inner_product(delta,m.beta) AS eta,
 list_inner_product(delta,list_transform(m.cov,lambda col:list_inner_product(col,delta))) AS variance FROM rows0),
limits AS (SELECT *,CASE WHEN isfinite(variance) AND (variance>0 OR (exposure=reference_value AND variance=0))
 THEN 1.959963984540054*sqrt(variance) ELSE error('rcs_curve: invalid variance') END AS halfwidth FROM calc)
SELECT point_id,exposure,reference_value,if(m.method='logit','OR','HR') AS measure,
 exp(eta) AS ratio,exp(eta-halfwidth) AS lower95,exp(eta+halfwidth) AS upper95
FROM limits WHERE CASE WHEN exp(eta-halfwidth)>0 AND isfinite(exp(eta+halfwidth)) THEN true
 ELSE error('rcs_curve: interval overflow') END ORDER BY point_id;
