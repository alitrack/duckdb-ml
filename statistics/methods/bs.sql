-- Cubic B-splines, separate regression intercept. Requires ns.sql.
CREATE OR REPLACE TEMP MACRO ml_stat_bs_knots(values0, df0 := 3) AS TABLE
FROM ml_stat__spline_knots(values0,df0,2);

-- Cox-de Boor recurrence. Repeated end knots contribute zero on empty spans.
CREATE OR REPLACE TEMP MACRO ml_stat__bs_step(t0,x0,b0,p0) AS (
 list_transform(range(1,len(b0)), lambda j:
   IF(b0[j]=0 OR t0[j+p0]=t0[j],0.0,b0[j]*((x0-t0[j])/(t0[j+p0]-t0[j]))) +
   IF(b0[j+1]=0 OR t0[j+1+p0]=t0[j+1],0.0,b0[j+1]*((t0[j+1+p0]-x0)/(t0[j+1+p0]-t0[j+1]))))
);

CREATE OR REPLACE TEMP MACRO ml_stat_bs_basis(variable0,knots0,values0) AS TABLE
WITH raw AS (SELECT variable0::VARCHAR AS nm,knots0::DOUBLE[] AS k,values0::DOUBLE[] AS xs),
valid AS MATERIALIZED (
 SELECT *,[k[1],k[1],k[1]] || k || [k[-1],k[-1],k[-1]] AS t FROM raw WHERE CASE
 WHEN nm IS NULL OR trim(nm)='' OR xs IS NULL OR len(xs)=0 THEN error('bs: invalid input')
 WHEN k IS NULL OR len(k)<2 OR list_sort(k)<>k OR list_unique(k)<>len(k)
 OR NOT isfinite(k[-1]-k[1]) THEN error('bs: expected increasing finite knots')
 WHEN len(list_filter(xs,lambda v:NOT isfinite(v)))>0 THEN error('bs: nonfinite data')
 ELSE true END
), points AS (
 SELECT t,generate_subscripts(xs,1) AS rid,unnest(xs) AS x FROM valid
), spans AS (
 -- Keep x unchanged outside the training range to extend the end cubics.
 SELECT *,greatest(4,least(len(t)-4,len(list_filter(t,lambda v:v<=x)))) AS span FROM points
), seeds AS (
 SELECT *,list_transform(range(1,len(t)),lambda i: (i=span)::DOUBLE) AS b FROM spans
), linear AS (SELECT rid,x,t,ml_stat__bs_step(t,x,b,1) AS b FROM seeds),
quadratic AS (SELECT rid,x,t,ml_stat__bs_step(t,x,b,2) AS b FROM linear),
cubic AS (SELECT rid,IF(x IS NULL,repeat([NULL::DOUBLE],len(t)-5),
                   ml_stat__bs_step(t,x,b,3)[2:]) AS row0 FROM quadratic),
expanded AS (SELECT list(row0 ORDER BY rid) AS xx FROM cubic)
SELECT nm AS variable,k AS knots,
 list_transform(range(1,len(k)+2),lambda j:'bs3-v1:'||nm||':'||k::VARCHAR||':'||j::VARCHAR) AS names,
 list_transform(range(1,len(k)+2),lambda j:[]::VARCHAR[]) AS levels,xx AS features
FROM valid CROSS JOIN expanded WHERE CASE WHEN len(list_filter(flatten(xx),lambda z:NOT isfinite(z)))>0
 THEN error('bs: numerical overflow') ELSE true END;
