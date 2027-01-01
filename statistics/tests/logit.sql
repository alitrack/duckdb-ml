CREATE TEMP TABLE cohort AS SELECT list([IF(i%17=0,NULL,i%7-3),IF(i%23=0,NULL,i%3+1),
 IF(i%31=0,NULL,i%5+1)] ORDER BY i) AS rows0,
 list((((i*37+i*i)%101)<40+6*(i%7-3)+8*(i%3=1)::INT)::INT ORDER BY i) AS y0 FROM range(1,361) r(i);
CREATE TEMP TABLE fullfit AS FROM ml_stat_fit_logit(['x','g','h'],[[],['2','1','3'],['4','1','3','2','5']],(select rows0 from cohort),(select y0 from cohort),[['x','g'],['g','h']]);
CREATE TEMP TABLE adjusted AS FROM ml_stat_fit_logit(['x','h','g'],[[],['4','1','3','2','5'],['2','1','3']],(select list_transform(rows0,lambda v:[v[1],v[3],v[2]]) from cohort),(select y0 from cohort));
SELECT IF(len(row_ids)=313 AND len(excluded_ids)=47 AND (report->>'events')::INT=143
 AND tested_block=5 AND lr.df=8 AND abs(lr.chisq-9.57744425945236)<1e-8
 AND abs(lr.p-.295944282417417)<1e-8 AND len(estimates)=18
 AND abs(estimates[18].odds_ratio-1.96164285856)<1e-8
 AND abs(estimates[18].or_low-.32801353739)<1e-8 AND abs(estimates[18].or_high-11.7313533312)<1e-8
 AND abs(estimates[18].p_value-.46028043794)<1e-8,'Interaction OK',error('interaction mismatch')) FROM fullfit;
SELECT IF(tested_block=3 AND lr.df=2 AND abs(lr.chisq-.654963294144)<1e-8
 AND abs(lr.p-.72073651878)<1e-8 AND abs(estimates[8].estimate+.143573922734)<1e-8,
 'Factor OK',error('factor mismatch')) FROM adjusted;
SELECT IF(abs(estimates[2].odds_ratio-9)<1e-8 AND lr.df=1 AND abs(lr.p-.147975959385)<1e-8,
 'Intercept baseline OK',error('null mismatch')) FROM ml_stat_fit_logit(['x'],[[]],[[0],[0],[0],[0],[1],[1],[1],[1]],[0,0,0,1,0,1,1,1]);

-- Saturated 3 x 2 design. Independent cell variances are proportional to
-- 1 for OLS and 10/(events*(10-events)) for log odds. Transform to contrasts.
CREATE TEMP TABLE cells AS SELECT list([i//10%3,i//30] ORDER BY i) AS xs,
 list((i%10<[1, 2, 4, 5, 7, 8][1+i//10])::INT ORDER BY i) AS ys FROM range(60) t(i);
CREATE TEMP TABLE inflation AS FROM ml_stat_fit_logit(['g','h'],[['0', '1', '2'],['0', '1']],
 (SELECT xs FROM cells),(SELECT ys FROM cells),[['g','h']],gvif0 := true);
WITH blocks AS (SELECT (report->'gvif')::STRUCT(block_id INT,df INT,gvif DOUBLE,adjusted DOUBLE)[] AS terms0 FROM inflation)
SELECT IF((SELECT (report->'gvif') IS NULL FROM fullfit)
 AND list_transform(terms0,lambda t:t.block_id)=[1,2,3]
 AND list_transform(terms0,lambda t:t.df)=[2,1,2]
 AND abs(terms0[1].gvif-6.427469135802469)<1e-9 AND abs(terms0[1].adjusted-1.5922453893169326)<1e-9
 AND abs(terms0[2].gvif-4.135815815815816)<1e-9 AND abs(terms0[2].adjusted-2.0336705278426535)<1e-9
 AND abs(terms0[3].gvif-9.822777777777778)<1e-9 AND abs(terms0[3].adjusted-1.7703477353657018)<1e-9
 ,'Term GVIF OK',error('GVIF mismatch')) FROM blocks;
