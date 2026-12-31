-- Evaluate the cubic radial terms inside the boundaries. Outside, use endpoint tangents.
CREATE OR REPLACE TEMP MACRO ml_stat_score_gam_gaussian(model0,values0) AS TABLE
WITH src AS (SELECT model0 AS m,values0::DOUBLE[] AS xs),
valid AS MATERIALIZED (
 SELECT * FROM src WHERE CASE
 WHEN m.kind IS DISTINCT FROM 'gaussian-tp-v1' OR m.knots IS NULL OR m.weights IS NULL
 OR len(m.knots) NOT BETWEEN 3 AND 512 OR len(m.weights)<>len(m.knots)
 OR list_unique(m.knots)<>len(m.knots) OR list_sort(m.knots)<>m.knots
 OR m.knots[1]<>0 OR m.knots[-1]<>1 OR m.span<=0 OR len(list_filter(
 [m.origin,m.span,m.intercept,m.linear] || m.weights,lambda v:v IS NULL OR NOT isfinite(v)))>0
 THEN error('gam: invalid model')
 WHEN xs IS NULL OR len(xs)=0 OR list_count(xs)<>len(xs) OR len(list_filter(xs,lambda v:NOT isfinite(v)))>0
 THEN error('gam: expected finite inputs') ELSE true END
), points AS (
 SELECT m,generate_subscripts(xs,1) AS row_id,(unnest(xs)-m.origin)/m.span AS z FROM valid
), scored AS MATERIALIZED (
 SELECT row_id,m.intercept+m.linear*z+list_inner_product(m.weights,list_transform(m.knots,lambda t:
 CASE WHEN z<0 THEN t*t*(t-3*z) WHEN z>1 THEN (1-t)*(1-t)*(1-t+3*(z-1))
 ELSE pow(abs(z-t),3) END)) AS prediction FROM points
)
SELECT row_id,IF(isfinite(prediction),prediction,error('gam: prediction overflow')) AS fit
FROM scored ORDER BY row_id;

CREATE OR REPLACE TEMP MACRO ml_stat_score_adjusted_gam_gaussian(model0,values0,rows0,names0) AS TABLE
WITH args AS MATERIALIZED (SELECT model0 AS m,values0::DOUBLE[] AS xs,rows0::DOUBLE[][] AS zs,names0::VARCHAR[] AS labels),
checked AS MATERIALIZED (
 SELECT * FROM args WHERE CASE WHEN m.kind IS DISTINCT FROM 'gaussian-adjusted-v1'
 OR m.names IS NULL OR len(m.names) NOT BETWEEN 1 AND 32 OR m.names IS DISTINCT FROM labels
 OR list_unique(labels)<>len(labels) OR len(list_filter(labels,lambda s:trim(s)=''))>0
 OR m.coefficients IS NULL OR len(m.coefficients)<>len(labels)
 OR len(list_filter(m.coefficients,lambda v:v IS NULL OR NOT isfinite(v)))>0
 THEN error('gam: invalid adjusted model or column order')
 WHEN zs IS NULL OR len(zs)<>len(xs) OR len(list_filter(zs,lambda z:z IS NULL OR len(z)<>len(labels)
 OR len(list_filter(z,lambda v:v IS NULL OR NOT isfinite(v)))>0))>0
 THEN error('gam: invalid covariate rows') ELSE true END
), predictions AS MATERIALIZED (
 SELECT s.row_id,s.fit+list_inner_product(c.zs[s.row_id],c.m.coefficients) AS prediction
 FROM checked c,LATERAL ml_stat_score_gam_gaussian(c.m.smooth,c.xs) s
)
SELECT row_id,IF(isfinite(prediction),prediction,error('gam: adjusted prediction overflow')) AS fit
FROM predictions ORDER BY row_id;

CREATE OR REPLACE TEMP MACRO ml_stat_score_additive_gam_gaussian(model0,rows0,names0) AS TABLE
WITH args AS MATERIALIZED (SELECT model0 AS m,rows0::DOUBLE[][] AS zs,names0::VARCHAR[] AS labels),
checked AS MATERIALIZED (
 SELECT * FROM args WHERE CASE WHEN m.kind IS DISTINCT FROM 'gaussian-additive-v1'
 OR m.names IS NULL OR m.names IS DISTINCT FROM labels OR list_unique(labels)<>len(labels)
 OR len(list_filter(labels,lambda s:trim(s)=''))>0 OR m.intercept IS NULL OR NOT isfinite(m.intercept)
 OR m.terms IS NULL OR len(m.terms) NOT BETWEEN 1 AND 6 OR list_count(m.terms)<>len(m.terms)
 OR m.coefficients IS NULL OR len(m.coefficients)>32 OR len(m.coefficients)+len(m.terms)<>len(labels)
 OR len(list_filter(m.coefficients,lambda v:v IS NULL OR NOT isfinite(v)))>0
 THEN error('gam: invalid additive model or column order')
 WHEN zs IS NULL OR len(zs)=0 OR len(list_filter(zs,lambda z:z IS NULL OR len(z)<>len(labels)
 OR len(list_filter(z,lambda v:v IS NULL OR NOT isfinite(v)))>0))>0
 THEN error('gam: invalid additive rows') ELSE true END
), parts AS MATERIALIZED (
 SELECT unnest(m.terms) AS term,generate_subscripts(m.terms,1) AS j,zs FROM checked
), curves AS MATERIALIZED (
 SELECT j,term,list_transform(zs,lambda z:z[j]) AS xs FROM parts
), sums AS (
 SELECT s.row_id,sum(s.fit ORDER BY c.j) AS total FROM curves c,LATERAL ml_stat_score_gam_gaussian(c.term,c.xs) s GROUP BY s.row_id
), predictions AS MATERIALIZED (
 SELECT row_id,total+m.intercept+list_inner_product(zs[row_id][len(m.terms)+1:],m.coefficients) AS prediction FROM sums,checked
)
SELECT row_id,IF(isfinite(prediction),prediction,error('gam: additive prediction overflow')) AS fit FROM predictions ORDER BY row_id;

CREATE OR REPLACE TEMP MACRO ml_stat_score_factor_gam_gaussian(model0,rows0,names0) AS TABLE
WITH saved AS MATERIALIZED (SELECT model0 AS artifact), encoded AS MATERIALIZED (
 FROM ml_stat_apply_design((SELECT artifact.dictionary FROM saved),names0,rows0)
)
FROM ml_stat_score_additive_gam_gaussian((SELECT artifact.fit FROM saved),
 (SELECT IF(len(excluded_ids)=0,features,error('gam: incomplete factor evaluation rows')) FROM encoded),
 (SELECT columns FROM encoded));

CREATE OR REPLACE TEMP MACRO ml_stat_score_by_gam_gaussian(model0,grid0,newgroups0) AS TABLE
WITH args AS MATERIALIZED (SELECT model0 AS m,grid0::DOUBLE[] AS gx,newgroups0::VARCHAR[] AS gl),
checked AS MATERIALIZED (
 SELECT * FROM args WHERE CASE WHEN m.kind IS DISTINCT FROM 'gaussian-by-v1' OR m.names IS NULL
 OR len(m.names) NOT BETWEEN 2 AND 6 OR list_unique(m.names)<>len(m.names)
 OR len(list_filter(m.names,lambda v:trim(v)=''))>0 OR len(m.terms) IS DISTINCT FROM len(m.names)
 OR list_count(m.terms)<>len(m.names) OR len(m.coefficients) IS DISTINCT FROM len(m.names)-1
 OR len(list_filter([m.intercept] || m.coefficients,lambda v:v IS NULL OR NOT isfinite(v)))>0
 THEN error('gam: invalid by-level model')
 WHEN gx IS NULL OR gl IS NULL OR len(gx)=0 OR len(gx)<>len(gl) OR list_count(gl)<>len(gl)
 OR NOT list_has_all(m.names,gl) THEN error('gam: unknown or misaligned prediction groups') ELSE true END
), requests AS MATERIALIZED (
 SELECT i,m.terms[j] AS curve,gx[i] AS x,m.intercept+IF(j=1,0,m.coefficients[j-1]) AS base
 FROM checked,range(1,len(gx)+1) r(i),LATERAL (SELECT list_position(m.names,gl[i]) AS j)
), predictions AS MATERIALIZED (
 SELECT i,base+s.fit AS prediction FROM requests,LATERAL ml_stat_score_gam_gaussian(curve,[x]) s
)
SELECT i AS row_id,IF(isfinite(prediction),prediction,error('gam: by-level prediction overflow')) AS fit
FROM predictions ORDER BY i;
