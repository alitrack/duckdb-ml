-- Two crossed factors, additive numeric controls and a common residual variance.
CREATE OR REPLACE TEMP MACRO ml_stat_factorial(y0,a0,b0,adjust0 := [],type0 := 'I') AS TABLE
WITH inputs AS MATERIALIZED (
 SELECT y0::DOUBLE[] AS yy,a0::VARCHAR[] AS aa,b0::VARCHAR[] AS bb,
        adjust0::DOUBLE[][] AS ww,type0::VARCHAR AS kind
), levels AS MATERIALIZED (
 SELECT *,list_sort(list_distinct(aa)) AS la,list_sort(list_distinct(bb)) AS lb,
        len(yy) AS n,len(ww) AS q FROM inputs
), checked AS MATERIALIZED (
 SELECT *,len(la)-1 AS da,len(lb)-1 AS db FROM levels
 WHERE CASE WHEN kind IN ('I','III') AND len(la)>=2 AND len(lb)>=2
 AND n>len(la)*len(lb)+q AND len(aa)=n AND len(bb)=n AND list_count(aa)=n AND list_count(bb)=n
 AND list_count(yy)=n AND list_bool_and(list_transform(yy,lambda v:isfinite(v)))
 AND list_count(ww)=q AND len(list_filter(ww,lambda w:len(w)<>n OR list_count(w)<>n
    OR NOT list_bool_and(list_transform(w,lambda v:isfinite(v)))))=0
 THEN true ELSE error('factorial: expected aligned complete data, two factors, residual df and I or III') END
), coded AS MATERIALIZED (
 SELECT *,list_transform(aa,lambda v:list_transform(la[:-2],lambda l:(v=l)::INT-(v=la[-1])::INT)) AS ca,
          list_transform(bb,lambda v:list_transform(lb[:-2],lambda l:(v=l)::INT-(v=lb[-1])::INT)) AS cb,
          list_concat(['A','B'],list_transform(range(1,q+1),lambda j:'adjust_'||j),['A:B']) AS labels,
          list_concat(repeat([1],da),repeat([2],db),range(3,q+3),repeat([q+3],da*db)) AS blocks
 FROM checked
), fitted AS MATERIALIZED (
 SELECT kind,labels,ml_ols_summary(json_object(
   'columns',list_transform(range(len(blocks)),lambda j:'x'||j),'anova_blocks',blocks,'target',yy,
   'rows',list_transform(range(1,n+1),lambda i:list_concat(ca[i],cb[i],list_transform(ww,lambda w:w[i]),
      flatten(list_transform(ca[i],lambda u:list_transform(cb[i],lambda v:u*v)))))
 )::VARCHAR)::JSON AS report FROM coded
), parsed AS MATERIALIZED (
 SELECT kind,labels,(report->>'df_residual')::BIGINT AS df_error,(report->>'residual_ss')::DOUBLE AS ss_error,
 unnest((report->'anova')::STRUCT(block_id BIGINT,ss_type VARCHAR,df BIGINT,ss DOUBLE,
 f_statistic DOUBLE,p_value DOUBLE,partial_eta_squared DOUBLE)[]) AS t FROM fitted
)
SELECT t.block_id AS term_id,labels[t.block_id] AS term,kind AS ss_type,t.df AS df,t.ss AS sum_sq,
 t.ss/t.df AS mean_sq,df_error,ss_error,ss_error/df_error AS mse,t.f_statistic AS f_statistic,
 t.p_value AS p_value,t.partial_eta_squared AS partial_eta_squared
FROM parsed WHERE t.ss_type=kind ORDER BY term_id;
