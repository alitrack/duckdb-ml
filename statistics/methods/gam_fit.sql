CREATE OR REPLACE TEMP MACRO ml_stat_fit_gam_gaussian(x0,y0,k0 := 10) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('x',x0,'y',y0,'k',k0)::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'k')::INT AS k,(r->>'edf')::DOUBLE AS edf,
 (r->>'gcv')::DOUBLE AS gcv,(r->'model')::STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,
 knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE) AS model FROM fitted;

-- Gaussian identity link, unit weights. GCV = n * RSS / (n - edf)^2.
CREATE OR REPLACE TEMP MACRO ml_stat_summary_gam_gaussian(x0,y0,k0 := 10) AS TABLE
WITH sample_gam AS MATERIALIZED (SELECT x0 AS xx, y0::DOUBLE[] AS yy, k0 AS basis_size),
report_gam AS MATERIALIZED (
 SELECT f.*, f.n-f.edf AS residual_df, f.edf-1 AS smooth_edf,
        list_var_samp(yy) AS response_variance
 FROM sample_gam, LATERAL ml_stat_fit_gam_gaussian(xx,yy,basis_size) f
), scaled_gam AS (
 SELECT *, gcv*(residual_df/n) AS scale_est FROM report_gam
)
SELECT * EXCLUDE(response_variance),
 1-scale_est/nullif(response_variance,0) AS adjusted_r_squared,
 1-(scale_est/nullif(response_variance,0))*(residual_df/(n-1)) AS deviance_explained
FROM scaled_gam;

-- Opt in to the larger report. One native call for all requested points.
CREATE OR REPLACE TEMP MACRO ml_stat_infer_gam_gaussian(x0,y0,grid0,k0 := 10) AS TABLE
WITH computed AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('x',x0,'y',y0,'k',k0,'at',grid0)::VARCHAR)::JSON AS r
), parsed AS (
 SELECT r, CASE WHEN (r->'inference') IS NULL THEN error('gam: missing inference, check grid and extension version')
 ELSE (r->'inference')::STRUCT(intercept STRUCT(estimate DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE),
 t DOUBLE,p DOUBLE,smooth_p DOUBLE,smooth_ref_df DOUBLE,basis_f DOUBLE,basis_p DOUBLE,df1 DOUBLE,df2 DOUBLE,
 points STRUCT(x DOUBLE,estimate DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE)[]) END AS info FROM computed
)
SELECT (r->>'n')::BIGINT AS n,(r->>'k')::INT AS k,(r->>'edf')::DOUBLE AS edf,
 (r->>'gcv')::DOUBLE AS gcv,(r->'model')::STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,
 knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE) AS model,info.* FROM parsed;

CREATE OR REPLACE TEMP MACRO ml_stat_fit_weighted_gam_gaussian(x0,y0,weights0,k0 := 10) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('x',x0,'y',y0,'k',k0,'weights',
   IF(weights0 IS NULL,error('gam: missing weights'),weights0))::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'k')::INT AS k,(r->>'edf')::DOUBLE AS edf,
 (r->>'gcv')::DOUBLE AS gcv,(r->'model')::STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,
 knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE) AS model,
 n-edf AS residual_df,edf-1 AS smooth_edf,(r->>'scale_est')::DOUBLE AS scale_est,
 (r->>'adjusted_r_squared')::DOUBLE AS adjusted_r_squared,
 (r->>'deviance_explained')::DOUBLE AS deviance_explained FROM fitted;

CREATE OR REPLACE TEMP MACRO ml_stat_fit_adjusted_gam_gaussian(x0,y0,rows0,names0,k0 := 10,weights0 := NULL) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('x',x0,'y',y0,'k',k0,'weights',weights0,
 'covariates',IF(rows0 IS NULL,error('gam: missing covariates'),rows0),'names',names0)::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'k')::INT AS k,(r->>'edf')::DOUBLE AS edf,
 (r->>'gcv')::DOUBLE AS gcv,CASE WHEN (r->>'parametric_intercept') IS NULL THEN error('gam: missing covariates')
 ELSE (r->'model')::STRUCT(kind VARCHAR,names VARCHAR[],coefficients DOUBLE[],
 smooth STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE)) END AS model,
 (r->>'parametric_intercept')::DOUBLE AS parametric_intercept,
 n-edf AS residual_df,edf-1-len((r->'model'->'names')::VARCHAR[]) AS smooth_edf,(r->>'scale_est')::DOUBLE AS scale_est,
 (r->>'adjusted_r_squared')::DOUBLE AS adjusted_r_squared,
 (r->>'deviance_explained')::DOUBLE AS deviance_explained FROM fitted;

CREATE OR REPLACE TEMP MACRO ml_stat_infer_adjusted_gam_gaussian(x0,y0,rows0,names0,grid0,newrows0,newnames0,k0 := 10,weights0 := NULL) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('x',x0,'y',y0,'k',k0,'weights',weights0,
 'evaluate',json_object('x',grid0,'rows',newrows0,'names',newnames0),
 'covariates',IF(rows0 IS NULL,error('gam: missing covariates'),rows0),'names',names0)::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'k')::INT AS k,(r->>'edf')::DOUBLE AS edf,
 (r->>'gcv')::DOUBLE AS gcv,CASE WHEN (r->>'parametric_intercept') IS NULL THEN error('gam: missing covariates')
 ELSE (r->'model')::STRUCT(kind VARCHAR,names VARCHAR[],coefficients DOUBLE[],
 smooth STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE)) END AS model,
 (r->>'parametric_intercept')::DOUBLE AS parametric_intercept,
 n-edf AS residual_df,edf-1-len((r->'model'->'names')::VARCHAR[]) AS smooth_edf,(r->>'scale_est')::DOUBLE AS scale_est,
 (r->>'adjusted_r_squared')::DOUBLE AS adjusted_r_squared,
 (r->>'deviance_explained')::DOUBLE AS deviance_explained,
 (r->'parameters')::STRUCT(term VARCHAR,estimate DOUBLE,se DOUBLE,t DOUBLE,p DOUBLE,lower DOUBLE,upper DOUBLE)[] AS parameters,
 (r->'points')::STRUCT(x DOUBLE,estimate DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE)[] AS points,
 (r->>'smooth_ref_df')::DOUBLE AS smooth_ref_df,(r->>'smooth_f_low')::DOUBLE AS smooth_f_low,
 (r->>'smooth_f_high')::DOUBLE AS smooth_f_high,
 coalesce((r->>'smooth_p')::DOUBLE,error('gam: adjusted smooth test requires a current build')) AS smooth_p FROM fitted;

CREATE OR REPLACE TEMP MACRO ml_stat_fit_additive_gam_gaussian(rows0,y0,names0,dims0,weights0 := NULL) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('rows',rows0,'names',names0,'smooths',dims0,'y',y0,'weights',weights0)::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'edf')::DOUBLE AS edf,(r->>'gcv')::DOUBLE AS gcv,
 (r->'smooth_edf')::DOUBLE[] AS smooth_edf,(r->'model')::STRUCT(kind VARCHAR,names VARCHAR[],intercept DOUBLE,
 terms STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE)[],
 coefficients DOUBLE[]) AS model FROM fitted;

CREATE OR REPLACE TEMP MACRO ml_stat_infer_additive_gam_gaussian(rows0,y0,names0,dims0,newrows0,newnames0,weights0 := NULL) AS TABLE
WITH fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('rows',rows0,'names',names0,'smooths',dims0,'y',y0,'weights',weights0,
 'evaluate',json_object('rows',newrows0,'names',newnames0))::VARCHAR)::JSON AS r
)
SELECT (r->>'n')::BIGINT AS n,(r->>'edf')::DOUBLE AS edf,(r->>'gcv')::DOUBLE AS gcv,
 (r->'smooth_edf')::DOUBLE[] AS smooth_edf,(r->'model')::STRUCT(kind VARCHAR,names VARCHAR[],intercept DOUBLE,
 terms STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE)[],
 coefficients DOUBLE[]) AS model,
 (r->>'scale_est')::DOUBLE AS scale_est,(r->>'residual_df')::DOUBLE AS residual_df,
 (r->'tests')::STRUCT(term VARCHAR,edf DOUBLE,ref_df DOUBLE,f_low DOUBLE,f_high DOUBLE,p DOUBLE)[] AS tests,
 (r->'points')::STRUCT(estimate DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE)[] AS points FROM fitted;

CREATE OR REPLACE TEMP MACRO ml_stat__factor_gam(rows0,y0,names0,dims0,refs0,pairs0,newrows0,newnames0,weights0 := NULL) AS TABLE
WITH training AS MATERIALIZED (
 FROM ml_stat_learn_design(names0,refs0,rows0,pairs0)
), prediction AS MATERIALIZED (
 FROM ml_stat_apply_design((SELECT dictionary FROM training),newnames0,newrows0)
), fitted AS MATERIALIZED (
 SELECT t.dictionary,t.term_map,ml_gam_gaussian(json_object('rows',t.features,'names',t.columns,
 'smooths',dims0,'y',y0,'weights',weights0,
 'groups',list_transform(t.term_map[len(dims0)+1:],lambda item:item.block_id::VARCHAR),
 'evaluate',json_object('rows',v.features,'names',v.columns))::VARCHAR)::JSON AS r
 FROM training t,prediction v WHERE CASE
 WHEN dims0 IS NULL OR len(dims0) NOT BETWEEN 1 AND 6 OR len(dims0)>=len(t.dictionary.inputs)
 OR list_count(t.dictionary.levels[1:len(dims0)])<>len(dims0)
 OR len(list_filter(t.dictionary.levels[1:len(dims0)],lambda lv:len(lv)>0))>0
 OR len(list_filter(t.dictionary.levels,lambda lv:len(lv)>0))=0
 THEN error('gam: require numeric smooths followed by at least one factor')
 WHEN len(list_filter(t.term_map,lambda item:item.rhs IS NOT NULL AND
 (list_position(t.dictionary.inputs,item.lhs.variable_name)<=len(dims0)
 OR list_position(t.dictionary.inputs,item.rhs.variable_name)<=len(dims0)
 OR (item.lhs.category IS NULL)=(item.rhs.category IS NULL))))>0
 THEN error('gam: interactions require one factor and one ordinary numeric predictor')
 WHEN len(v.excluded_ids)>0 THEN error('gam: incomplete factor evaluation rows') ELSE true END
), decoded AS MATERIALIZED (
 SELECT dictionary,term_map,(r->>'n')::BIGINT AS n,(r->>'edf')::DOUBLE AS edf,(r->>'gcv')::DOUBLE AS gcv,
 (r->'smooth_edf')::DOUBLE[] AS smooth_edf,(r->'model')::STRUCT(kind VARCHAR,names VARCHAR[],intercept DOUBLE,
 terms STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE)[],
 coefficients DOUBLE[]) AS fit_model,(r->>'scale_est')::DOUBLE AS scale_est,(r->>'residual_df')::DOUBLE AS residual_df,
 (r->'tests')::STRUCT(term VARCHAR,edf DOUBLE,ref_df DOUBLE,f_low DOUBLE,f_high DOUBLE,p DOUBLE)[] AS smooth_tests,
 coalesce((r->'ordinary_tests')::STRUCT(term VARCHAR,df BIGINT,f DOUBLE,p DOUBLE)[],
 error('gam: factor tests require a current build')) AS ordinary_tests,
 (r->'points')::STRUCT(estimate DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE)[] AS points FROM fitted
)
SELECT n,edf,gcv,smooth_edf,scale_est,residual_df,struct_pack(dictionary:=dictionary,fit:=fit_model) AS model,
 list_transform(smooth_tests,lambda s,j:struct_update(s,term:=dictionary.inputs[j])) AS tests,
 ordinary_tests,term_map[len(smooth_edf)+1:] AS descriptors,list_transform(term_map[len(smooth_edf)+1:],lambda item,j:
 struct_pack(term:=item.lhs.variable_name,category:=item.lhs.category,reference_level:=item.lhs.reference_level,
 estimate:=fit_model.coefficients[j])) AS coefficients,points FROM decoded;

CREATE OR REPLACE TEMP MACRO ml_stat_infer_factor_gam_gaussian(rows0,y0,names0,dims0,refs0,newrows0,newnames0,weights0 := NULL) AS TABLE
SELECT * EXCLUDE(descriptors) REPLACE (list_transform(ordinary_tests,lambda t:
 struct_update(t,term:=model.dictionary.inputs[t.term::BIGINT])) AS ordinary_tests)
FROM ml_stat__factor_gam(rows0,y0,names0,dims0,refs0,[],newrows0,newnames0,weights0);

CREATE OR REPLACE TEMP MACRO ml_stat_infer_interaction_gam_gaussian(rows0,y0,names0,dims0,refs0,pairs0,newrows0,newnames0,weights0 := NULL) AS TABLE
SELECT * EXCLUDE(descriptors) REPLACE (
 list_transform(ordinary_tests,lambda t:struct_pack(variables:=CASE WHEN t.term::BIGINT<=len(model.dictionary.inputs)
 THEN [model.dictionary.inputs[t.term::BIGINT]] ELSE model.dictionary.pairs[t.term::BIGINT-len(model.dictionary.inputs)] END,
 df:=t.df,f:=t.f,p:=t.p)) AS ordinary_tests,
 list_transform(descriptors,lambda d,j:struct_pack(lhs:=d.lhs,rhs:=d.rhs,estimate:=coefficients[j].estimate)) AS coefficients)
FROM ml_stat__factor_gam(rows0,y0,names0,dims0,refs0,pairs0,newrows0,newnames0,weights0)
WHERE IF(len(model.dictionary.pairs)>0,true,error('gam: expected interaction pairs'));

-- One joint fit with one centered smooth per unordered factor level.
CREATE OR REPLACE TEMP MACRO ml_stat_infer_by_gam_gaussian(x0,y0,groups0,ref0,grid0,newgroups0,k0 := 10,weights0 := NULL) AS TABLE
WITH data_by AS MATERIALIZED (
 SELECT x0::DOUBLE[] AS xs,groups0::VARCHAR[] AS labels,ref0::VARCHAR AS ref,
 grid0::DOUBLE[] AS gx,newgroups0::VARCHAR[] AS gl
), levels_by AS MATERIALIZED (
 SELECT *,[ref] || list_sort(list_filter(list_distinct(labels),lambda v:v<>ref)) AS lv
 FROM data_by WHERE CASE WHEN labels IS NULL OR xs IS NULL OR len(xs)<>len(labels)
 OR list_unique(labels) NOT BETWEEN 2 AND 6 OR list_count(labels)<>len(labels)
 OR ref IS NULL OR NOT list_contains(labels,ref) THEN error('gam: invalid training groups or reference')
 WHEN gx IS NULL OR gl IS NULL OR len(gx)<>len(gl) OR list_count(gl)<>len(gl)
 OR NOT list_has_all(labels,gl) THEN error('gam: unknown or misaligned prediction groups') ELSE true END
), fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('by_level',true,'names',lv,'smooths',repeat([k0],len(lv)),
 'rows',list_transform(xs,lambda v,i:[v,list_position(lv,labels[i])]),'y',y0,'weights',weights0,
 'evaluate',json_object('names',lv,'rows',list_transform(gx,lambda v,i:[v,list_position(lv,gl[i])])))::VARCHAR)::JSON AS r
 FROM levels_by
)
SELECT (r->>'n')::BIGINT AS n,(r->>'edf')::DOUBLE AS edf,(r->>'gcv')::DOUBLE AS gcv,
 (r->>'scale_est')::DOUBLE AS scale_est,(r->>'residual_df')::DOUBLE AS residual_df,
 (r->'model')::STRUCT(kind VARCHAR,names VARCHAR[],intercept DOUBLE,
 terms STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE)[],
 coefficients DOUBLE[]) AS model,
 (r->'tests')::STRUCT(term VARCHAR,edf DOUBLE,ref_df DOUBLE,f_low DOUBLE,f_high DOUBLE,p DOUBLE)[] AS tests,
 (r->'ordinary_tests'->0)::STRUCT(term VARCHAR,df BIGINT,f DOUBLE,p DOUBLE) AS group_test,
 (r->'points')::STRUCT(estimate DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE)[] AS points FROM fitted;

-- The first two levels determine the signed comparison. Additional levels
-- retain their own offset and smooth in both models of the partial F test.
CREATE OR REPLACE TEMP MACRO ml_stat_contrast_by_gam_gaussian(x0,y0,groups0,left0,right0,grid0,k0 := 10,weights0 := NULL) AS TABLE
WITH supplied AS MATERIALIZED (
 SELECT x0::DOUBLE[] AS xs,groups0::VARCHAR[] AS labels,[left0::VARCHAR,right0::VARCHAR] AS pair,
 grid0::DOUBLE[] AS gx
), ordered AS MATERIALIZED (
 SELECT *,pair || list_sort(list_filter(list_distinct(labels),lambda v:NOT list_contains(pair,v))) AS lv
 FROM supplied WHERE CASE WHEN labels IS NULL OR xs IS NULL OR len(xs)<>len(labels)
 OR list_unique(labels) NOT BETWEEN 2 AND 6 OR list_count(labels)<>len(labels)
 OR list_unique(pair)<>2 OR NOT list_has_all(labels,pair)
 THEN error('gam: expected two distinct observed groups and aligned training labels')
 WHEN gx IS NULL OR len(gx) NOT BETWEEN 1 AND 4096 OR list_count(gx)<>len(gx)
 THEN error('gam: invalid contrast grid') ELSE true END
), fitted AS MATERIALIZED (
 SELECT pair,gx,ml_gam_gaussian(json_object('by_level',true,'compare_first_two',true,
 'names',lv,'smooths',repeat([k0],len(lv)),'rows',list_transform(xs,lambda v,i:[v,list_position(lv,labels[i])]),
 'y',y0,'weights',weights0,'evaluate',json_object('names',lv,'rows',list_transform(gx,lambda v:[v,1])))::VARCHAR)::JSON AS r
 FROM ordered
)
SELECT pair[1] AS left_group,pair[2] AS right_group,(r->>'n')::BIGINT AS n,
 (r->>'edf')::DOUBLE AS edf,(r->>'gcv')::DOUBLE AS gcv,
 (r->'model')::STRUCT(kind VARCHAR,names VARCHAR[],intercept DOUBLE,
 terms STRUCT(kind VARCHAR,origin DOUBLE,span DOUBLE,knots DOUBLE[],weights DOUBLE[],intercept DOUBLE,linear DOUBLE)[],
 coefficients DOUBLE[]) AS model,
 (r->'shape_test')::STRUCT(df1 BIGINT,df2 DOUBLE,f DOUBLE,p DOUBLE) AS shape_test,
 list_transform((r->'differences')::STRUCT(estimate DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE)[],
 lambda d,i:struct_insert(d,x:=gx[i])) AS differences FROM fitted;

-- One fixed-basis family. No penalized estimates are used as band centers.
CREATE OR REPLACE TEMP MACRO ml_stat_bands_by_gam_gaussian(x0,y0,groups0,grid0,k0 := 10,weights0 := NULL) AS TABLE
WITH supplied AS MATERIALIZED (
 SELECT x0::DOUBLE[] AS xs,groups0::VARCHAR[] AS labels,grid0::DOUBLE[] AS gx
), ordered AS MATERIALIZED (
 SELECT *,list_sort(list_distinct(labels)) AS lv FROM supplied WHERE CASE
 WHEN labels IS NULL OR xs IS NULL OR len(xs)<>len(labels) OR list_count(labels)<>len(labels)
 OR list_unique(labels) NOT BETWEEN 2 AND 6 THEN error('gam: expected 2 to 6 observed groups and aligned labels')
 WHEN gx IS NULL OR len(gx) NOT BETWEEN 1 AND 4096 OR list_count(gx)<>len(gx)
 THEN error('gam: invalid band grid') ELSE true END
), fitted AS MATERIALIZED (
 SELECT ml_gam_gaussian(json_object('by_level',true,'all_bands',true,
 'names',lv,'smooths',repeat([k0],len(lv)),'rows',list_transform(xs,lambda v,i:[v,list_position(lv,labels[i])]),
 'y',y0,'weights',weights0,'evaluate',json_object('names',lv,'rows',list_transform(gx,lambda v:[v,1])))::VARCHAR)::JSON AS r
 FROM ordered
)
SELECT (r->>'n')::BIGINT AS n,(r->>'critical')::DOUBLE AS critical,
 (r->'pairs')::STRUCT(left_group VARCHAR,right_group VARCHAR,
 shape_test STRUCT(df1 BIGINT,df2 DOUBLE,f DOUBLE,p DOUBLE,holm DOUBLE,bonferroni DOUBLE,bh_fdr DOUBLE),
 band STRUCT(x DOUBLE,estimate DOUBLE,se DOUBLE,lower DOUBLE,upper DOUBLE)[])[] AS pairs FROM fitted;
