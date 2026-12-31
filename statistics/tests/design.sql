-- Same fixture as R model.matrix(~x+g+h+x:g+g:h), dropping only the intercept.
CREATE TEMP TABLE cohort AS SELECT list([IF(i%17=0,NULL,i%7-3),IF(i%23=0,NULL,i%3+1),
 IF(i%31=0,NULL,i%5+1)] ORDER BY i) AS rows0,list(1+(i*7)%29 ORDER BY i) AS ts,
 list((i%4<>0)::INT ORDER BY i) AS es FROM range(1,361) r(i);
CREATE TEMP TABLE train AS FROM ml_stat_fit_design(['x','g','h'],[[],['2','1','3'],['4','1','3','2','5']],
 (SELECT rows0 FROM cohort),[['x','g'],['g','h']]);
SELECT IF(len(row_ids)=313 AND len(excluded_ids)=47 AND len(columns)=17 AND len(list_distinct(columns))=17
 AND term_map[10].lhs.category='1' AND term_map[10].rhs.category='1'
 AND term_map[11].lhs.category='3' AND term_map[11].rhs.category='1'
 AND term_map[11].lhs.reference_level='2' AND term_map[11].rhs.reference_level='4'
 AND features[2]=[-1,0,1,0,1,0,0,0,-1,0,0,0,1,0,0,0,0],
 'Design OK',error('design mismatch')) FROM train;
SELECT IF(row_ids=[1,3] AND excluded_ids=[2] AND features=[[2,3,6],[0,5,0]],
 'Numeric OK',error('numeric mismatch')) FROM ml_stat_fit_design(['a','b'],[[],[]],[[2,3],[NULL,4],[0,5]],[['a','b']]);
SELECT IF(features=[[0,0],[1,0],[0,1]] AND excluded_ids=[] AND len(list_distinct(columns))=2,
 'Labels OK',error('labels mismatch')) FROM ml_stat_fit_design(['分期'],[['B','A:B','A=B']],[['B'],['A:B'],['A=B']]);
CREATE TEMP TABLE aligned AS SELECT columns,features,list_select(ts,row_ids) AS t,list_select(es,row_ids) AS e
 FROM train CROSS JOIN cohort;
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_cox((SELECT columns FROM aligned),(SELECT t FROM aligned),
 (SELECT e FROM aligned),(SELECT features FROM aligned),ties:='efron');
-- The final interaction is one contiguous block, with degrees of freedom derived from the map.
WITH result AS MATERIALIZED (
 SELECT ml_cox_summary(json_object('time',t,'event',e,'x',features,'ties','efron',
 'lr_last',len(list_filter(term_map,lambda v:v.block_id=5)))::VARCHAR)::JSON AS r
 FROM aligned CROSS JOIN (SELECT term_map FROM train)
)
SELECT IF((r->>'$.lr_test.df')::INT=8 AND abs((r->>'$.lr_test.chisq')::DOUBLE-2.7369515853433768)<1e-8
 AND abs((r->>'$.lr_test.p')::DOUBLE-.94976578778913312)<1e-9,
 'Interaction LR OK',error('interaction LR mismatch')) FROM result;
