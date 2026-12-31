-- Discrete orthonormal polynomials with positive leading coefficients.
-- Use the same three-term recurrence for training and new observations.
CREATE OR REPLACE TEMP MACRO ml_stat__poly_step(z0,q0,prev0,a0,b0) AS (
 list_transform(z0,lambda v,i: (v-a0)*q0[i]-b0*prev0[i])
);

CREATE OR REPLACE TEMP MACRO ml_stat_poly_fit(values0,degree0 := 1) AS TABLE
WITH RECURSIVE src AS (SELECT values0::DOUBLE[] AS xs),
checked AS MATERIALIZED (
 SELECT len(xs) AS n,xs,list_min(xs) AS origin,list_max(xs)-list_min(xs) AS span,
 CASE WHEN xs IS NULL OR list_count(xs)<>len(xs) OR len(xs)<2
       OR NOT isfinite(list_max(xs)-list_min(xs)) THEN error('poly: expected finite complete training data')
      WHEN degree0>=1 AND degree0<list_unique(xs) AND degree0=trunc(degree0) THEN degree0::BIGINT
      ELSE error('poly: positive integer degree below distinct count required') END AS d FROM src
), seed AS (
 SELECT *,list_transform(xs,lambda v:(v-origin)/span) AS z,repeat([1/sqrt(n)],n) AS unit FROM checked
), rec AS (
 SELECT 0::BIGINT AS j,d,z,repeat([0::DOUBLE],n) AS previous,unit AS cur,
        []::DOUBLE[] AS alphas,[0.0::DOUBLE] AS betas,[unit] AS history FROM seed
 UNION ALL
 SELECT j+1,d,z,cur,next_q,list_append(alphas,a),list_append(betas,b),list_append(history,next_q)
 FROM (
  SELECT *,list_inner_product(z,list_transform(cur,lambda v:v*v)) AS a,
    ml_stat__poly_step(z,cur,previous,a,betas[-1]) AS residual,
    sqrt(list_inner_product(residual,residual)) AS b,
    CASE WHEN NOT isfinite(b) OR b<=0 THEN error('poly: degenerate recurrence')
         ELSE list_transform(residual,lambda v:v/b) END AS next_q
  FROM rec WHERE j<d
 ) steps
 WHERE CASE WHEN NOT isfinite(list_inner_product(next_q,next_q)) OR abs(list_inner_product(next_q,next_q)-1)>1e-9
 OR list_max(list_transform(history,lambda col:abs(list_inner_product(col,next_q))))>1e-9
 THEN error('poly: loss of orthogonality') ELSE true END
)
SELECT struct_pack(kind:='orthopoly-v1',n:=n,origin:=origin,span:=span,alpha:=alphas,beta:=betas[2:]) AS spec
FROM rec CROSS JOIN checked WHERE j=rec.d;

CREATE OR REPLACE TEMP MACRO ml_stat_poly_basis(variable0,spec0,values0) AS TABLE
WITH RECURSIVE src AS (SELECT variable0::VARCHAR AS nm,spec0 AS s,values0::DOUBLE[] AS xs),
checked AS MATERIALIZED (
 SELECT *,len(s.alpha) AS d FROM src WHERE CASE
 WHEN nm IS NULL OR trim(nm)='' OR xs IS NULL OR len(xs)=0 OR len(list_filter(xs,lambda v:NOT isfinite(v)))>0
 THEN error('poly: invalid scoring input')
 WHEN s.kind IS DISTINCT FROM 'orthopoly-v1' OR s.n IS NULL OR NOT isfinite(s.n) OR s.n<>trunc(s.n) OR s.origin IS NULL OR s.span IS NULL
 OR NOT isfinite(s.origin) OR NOT isfinite(s.span) OR s.span<=0 OR s.alpha IS NULL OR s.beta IS NULL
 OR len(s.alpha)<1 OR s.n<=len(s.alpha) OR len(s.beta)<>len(s.alpha)
 OR len(list_filter(s.alpha,lambda v:v IS NULL OR NOT isfinite(v)))>0
 OR len(list_filter(s.beta,lambda v:v IS NULL OR NOT isfinite(v) OR v<=0))>0
 THEN error('poly: invalid specification') ELSE true END
), rec AS (
 SELECT 0::BIGINT AS j,d,s,list_transform(xs,lambda v:(v-s.origin)/s.span) AS z,
 repeat([0::DOUBLE],len(xs)) AS previous,repeat([1/sqrt(s.n)],len(xs)) AS cur,[]::DOUBLE[][] AS cols FROM checked
 UNION ALL
 SELECT j+1,d,s,z,cur,next_q,list_append(cols,next_q) FROM (
  SELECT *,list_transform(ml_stat__poly_step(z,cur,previous,s.alpha[j+1],IF(j=0,0.0,s.beta[j])),
    lambda v:v/s.beta[j+1]) AS next_q FROM rec WHERE j<d
 ) steps
)
SELECT nm AS variable,checked.s AS spec,
 list_transform(range(1,rec.d+1),lambda i:'poly:'||rec.s::VARCHAR||':'||nm||':'||i::VARCHAR) AS names,
 list_transform(range(1,rec.d+1),lambda i:[]::VARCHAR[]) AS levels,
 list_transform(range(1,len(xs)+1),lambda i:list_transform(cols,lambda col:col[i])) AS features
FROM rec CROSS JOIN checked WHERE j=rec.d AND CASE WHEN len(list_filter(flatten(cols),lambda v:NOT isfinite(v)))>0
 THEN error('poly: numerical overflow') ELSE true END;
