-- Numeric slots have an empty level list. For factors the first level is the reference.
CREATE OR REPLACE TEMP MACRO ml_stat__design_matrix(spec0, names0, data0, training0) AS TABLE
WITH cfg AS MATERIALIZED (
 SELECT spec0 AS d,names0::VARCHAR[] AS nm,data0::VARCHAR[][] AS raw_rows
), valid AS MATERIALIZED (
 SELECT * FROM cfg WHERE CASE
 WHEN d.kind IS DISTINCT FROM 'treatment-v1' OR nm IS NULL OR nm IS DISTINCT FROM d.inputs
 OR len(nm)=0 OR len(list_distinct(nm))<>len(nm) OR len(list_filter(nm,lambda v:trim(v)=''))>0
 THEN error('design: invalid dictionary or input order')
 WHEN d.levels IS NULL OR len(d.levels)<>len(nm) OR len(list_filter(d.levels,lambda a:
 a IS NULL OR len(a)=1 OR len(list_distinct(a))<>len(a) OR len(list_filter(a,lambda v:trim(v)=''))>0))>0
 THEN error('design: invalid levels')
 WHEN d.pairs IS NULL OR len(list_filter(d.pairs,lambda a:a IS NULL OR len(a)<>2 OR list_count(a)<>2
 OR a[1]=a[2] OR NOT list_contains(nm,a[1]) OR NOT list_contains(nm,a[2])))>0
 OR len(list_distinct(list_transform(d.pairs,lambda a:to_json(list_sort(a))::VARCHAR)))<>len(d.pairs)
 THEN error('design: invalid interaction')
 WHEN raw_rows IS NULL OR len(raw_rows)=0 OR len(list_filter(raw_rows,lambda a:a IS NULL OR len(a)<>len(nm)))>0
 THEN error('design: invalid rows') ELSE true END
), vars AS MATERIALIZED (
 SELECT j,nm[j] AS variable,d.levels[j] AS lv FROM valid,range(1,len(nm)+1) r(j)
), cells AS MATERIALIZED (
 SELECT i,j,variable,lv,raw_rows[i][j] AS v FROM valid,vars,range(1,len(raw_rows)+1) r(i)
 WHERE CASE WHEN raw_rows[i][j] IS NULL THEN true
 WHEN len(lv)=0 AND NOT coalesce(isfinite(try_cast(raw_rows[i][j] AS DOUBLE)),false)
 THEN error('design: invalid numeric value')
 WHEN len(lv)>0 AND NOT list_contains(lv,raw_rows[i][j]) THEN error('design: unknown level') ELSE true END
), ids AS MATERIALIZED (
 SELECT i,count(v)=count(*) AS keep FROM cells GROUP BY i
), retained AS MATERIALIZED (
 SELECT * FROM cells JOIN ids USING(i) WHERE keep
), checked AS MATERIALIZED (
 SELECT * FROM valid WHERE CASE WHEN NOT EXISTS (FROM retained) THEN error('design: no complete rows')
 WHEN training0 AND EXISTS (SELECT j FROM retained GROUP BY j HAVING max(len(lv))>0 AND count(DISTINCT v)<>max(len(lv)))
 THEN error('design: unobserved training level') ELSE true END
), components AS MATERIALIZED (
 SELECT j,k,struct_pack(variable_name:=variable,category:=lv[k],reference_level:=lv[1]) AS part
 FROM vars,range(2,greatest(len(lv),2)+1) r(k)
), combinations AS (
 SELECT b,list_position(nm,d.pairs[b][1]) AS j1,list_position(nm,d.pairs[b][2]) AS j2
 FROM checked,range(1,len(d.pairs)+1) r(b)
), terms AS MATERIALIZED (
 SELECT j AS block_id,j,k,NULL::BIGINT AS j2,NULL::BIGINT AS k2,part AS lhs,NULL AS rhs FROM components
 UNION ALL
 SELECT len(nm)+b,a.j,a.k,z.j,z.k,a.part,z.part FROM checked,combinations
 JOIN components a ON a.j=j1 JOIN components z ON z.j=j2
), encoded AS MATERIALIZED (
 SELECT i,j,k,CASE WHEN len(lv)=0 THEN v::DOUBLE ELSE (v=lv[k])::DOUBLE END AS val
 FROM retained JOIN components USING(j)
), matrix AS (
 SELECT a.i,list(CASE WHEN t.j2 IS NULL THEN a.val
 WHEN z.val IS NULL OR NOT isfinite(a.val*z.val) THEN error('design: invalid product')
 ELSE a.val*z.val END ORDER BY block_id,t.k2,t.k) AS x
 FROM terms t JOIN encoded a ON a.j=t.j AND a.k=t.k
 LEFT JOIN encoded z ON z.i=a.i AND z.j=t.j2 AND z.k=t.k2 GROUP BY a.i
), mapping AS (
 SELECT list(struct_pack(block_id:=block_id,lhs:=lhs,rhs:=rhs) ORDER BY block_id,k2,k) AS descriptors FROM terms
)
SELECT d AS dictionary,descriptors AS term_map,list_transform(descriptors,lambda a:to_json(a)::VARCHAR) AS columns,
 (SELECT list(i ORDER BY i) FROM matrix) AS row_ids,(SELECT list(x ORDER BY i) FROM matrix) AS features,
 (SELECT coalesce(list(i ORDER BY i),[]) FROM ids WHERE NOT keep) AS excluded_ids
FROM checked CROSS JOIN mapping;

CREATE OR REPLACE TEMP MACRO ml_stat_fit_design(input_names,level_lists,input_rows,interactions := []) AS TABLE
FROM ml_stat__design_matrix(struct_pack(kind:='treatment-v1',inputs:=input_names::VARCHAR[],
 levels:=level_lists::VARCHAR[][],pairs:=interactions::VARCHAR[][]),input_names,input_rows,true);

CREATE OR REPLACE TEMP MACRO ml_stat_apply_design(saved_dictionary,input_names,input_rows) AS TABLE
FROM ml_stat__design_matrix(saved_dictionary,input_names,input_rows,false);

-- NULL reference marks a numeric column. Learn labels from complete training data only.
CREATE OR REPLACE TEMP MACRO ml_stat_learn_design(names0,refs0,rows0,interactions := []) AS TABLE
WITH supplied AS MATERIALIZED (
 SELECT names0::VARCHAR[] AS labels,refs0::VARCHAR[] AS refs,rows0::VARCHAR[][] AS data_rows
), observed AS MATERIALIZED (
 SELECT labels,refs,data_rows,list_transform(refs,lambda ref,j:CASE WHEN ref IS NULL THEN []::VARCHAR[]
 ELSE list_sort(list_distinct(list_transform(data_rows,lambda row_values:row_values[j]))) END) AS found
 FROM supplied WHERE CASE WHEN labels IS NULL OR refs IS NULL OR len(refs)<>len(labels)
 THEN error('design: expected one reference slot per column')
 WHEN data_rows IS NULL OR len(data_rows)=0 OR len(list_filter(data_rows,lambda r:r IS NULL OR len(r)<>len(labels) OR list_count(r)<>len(r)))>0
 THEN error('design: expected complete training rows') ELSE true END
), learned AS MATERIALIZED (
 SELECT list_transform(refs,lambda ref,j:CASE WHEN ref IS NULL THEN []::VARCHAR[]
 WHEN NOT list_contains(found[j],ref) THEN error('design: unobserved reference')
 ELSE [ref] || list_filter(found[j],lambda v:v<>ref) END) AS levels0 FROM observed
)
FROM ml_stat_fit_design(names0,(SELECT levels0 FROM learned),rows0,interactions);
