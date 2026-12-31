-- One exposure, optional numeric adjustment rows. NULL predictor cells exclude a row.
CREATE OR REPLACE TEMP MACRO ml_stat_fit_rcs(method0,x0,event0,time0 := [],adjust0 := [],nk0 := 5,knots0 := []) AS TABLE
WITH cfg AS MATERIALIZED (SELECT method0::VARCHAR AS meth,x0::DOUBLE[] AS xx,event0::DOUBLE[] AS yy,
 time0::DOUBLE[] AS tt,adjust0::DOUBLE[][] AS zz,knots0::DOUBLE[] AS fixed),
valid AS MATERIALIZED (SELECT * FROM cfg WHERE CASE WHEN meth IN ('logit','efron','breslow') AND len(xx)>0
 AND len(yy)=len(xx) AND len(tt)=if(meth='logit',0,len(xx)) AND fixed IS NOT NULL
 AND (len(zz)=0 OR (len(zz)=len(xx) AND len(zz[1])>0 AND len(list_filter(zz,lambda r:r IS NULL OR len(r)<>len(zz[1])))=0))
 AND len(list_filter(yy,lambda a:a IS NULL OR a NOT IN (0,1)))=0
 AND len(list_filter(tt,lambda a:a IS NULL OR NOT isfinite(a) OR a<=0))=0
 AND len(list_filter(list_concat(xx,flatten(zz)),lambda a:NOT isfinite(a)))=0
 THEN true ELSE error('fit_rcs: invalid method, shape, outcome or time') END),
ids AS (SELECT *,list_filter(range(1,len(xx)+1),lambda i:xx[i] IS NOT NULL AND
 (len(zz)=0 OR list_count(zz[i])=len(zz[i]))) AS rid FROM valid),
cohort AS MATERIALIZED (SELECT *,list_select(xx,rid) AS x,list_select(yy,rid) AS y,
 if(meth='logit',[],list_select(tt,rid)) AS times FROM ids),
selected AS MATERIALIZED (SELECT *,(SELECT knots FROM ml_stat__rcs_knots((SELECT x FROM cohort),nk0,(SELECT fixed FROM cohort))) AS k FROM cohort),
basis AS MATERIALIZED (FROM ml_stat_rcs_basis('exposure',(SELECT k FROM selected),(SELECT x FROM selected))),
design AS MATERIALIZED (SELECT meth,rid,y,times,k,names,len(k)-1 AS w,
 list_transform(rid,lambda idx,j:list_concat(zz[idx],features[j])) AS rows1 FROM selected CROSS JOIN basis),
fits AS MATERIALIZED (SELECT *,len(rows1[1]) AS p,CASE WHEN meth='logit' THEN
 ml_logit_summary(json_object('columns',list_transform(range(len(rows1[1])),lambda i:'x'||i::VARCHAR),
 'rows',rows1,'target',y,'lr_last',w-cut,'slope_cov',cut=0)::VARCHAR)
 ELSE ml_cox_summary(json_object('time',times,'event',y,'x',rows1,'ties',meth,
 'lr_last',w-cut,'slope_cov',cut=0)::VARCHAR) END::JSON AS rep FROM design CROSS JOIN range(2) r(cut)),
parsed AS MATERIALIZED (SELECT *, (rep->'lr_test')::STRUCT(df INT,chisq DOUBLE,p DOUBLE,reduced_loglik DOUBLE) AS lr,
 (rep->'slope_cov')::DOUBLE[] AS cv FROM fits),
solved AS (SELECT a.*,b.lr AS nl, CASE WHEN meth='logit' THEN (rep->'$.coefficients[*].estimate')::DOUBLE[]
 ELSE (rep->'$.terms[*].beta')::DOUBLE[] END AS co FROM parsed a CROSS JOIN
 (SELECT lr FROM parsed WHERE cut=1) b WHERE a.cut=0)
SELECT rid AS row_ids,k AS knots,lr AS overall,nl AS nonlinear,
 struct_pack(kind:='rcs-ratio-v1',method:=meth,inputs:=names,beta:=co[-w:],
 cov:=list_transform(range(p-w,p),lambda j:cv[j*p+p-w+1:(j+1)*p])) AS model
FROM solved WHERE CASE WHEN lr.df=w AND nl.df=w-1 AND lr.p BETWEEN 0 AND 1 AND nl.p BETWEEN 0 AND 1
 AND len(cv)=p*p AND len(co)=p+(meth='logit')::INT AND (meth='logit' OR (rep->>'ties')=meth)
 THEN true ELSE error('fit_rcs: incompatible report') END;
