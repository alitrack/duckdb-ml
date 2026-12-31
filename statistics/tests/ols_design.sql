CREATE TEMP TABLE cohort AS SELECT list([IF(i%17=0,NULL,i%7-3),IF(i%23=0,NULL,i%3+1),
 IF(i%31=0,NULL,i%5+1)] ORDER BY i) AS rows0,
 list(10+2*(i%7-3)+3*(i%3=0)::INT+((i*37+i*i)%101)/10 ORDER BY i) AS y0 FROM range(1,361) r(i);
CREATE TEMP TABLE fullfit AS FROM ml_stat_fit_ols(['x','g','h'],[[],['2','1','3'],['4','1','3','2','5']],(select rows0 from cohort),(select y0 from cohort),[['x','g'],['g','h']]);
CREATE TEMP TABLE adjusted AS FROM ml_stat_fit_ols(['x','h','g'],[[],['4','1','3','2','5'],['2','1','3']],(select list_transform(rows0,lambda v:[v[1],v[3],v[2]]) from cohort),(select y0 from cohort));
SELECT IF(len(row_ids)=313 AND len(excluded_ids)=47 AND tested_block=5
 AND block_f.df1=8 AND block_f.df2=295 AND abs(block_f.statistic-1.68369845397)<1e-8
 AND abs(block_f.p-.101802809669)<1e-8 AND abs((report->>'r_squared')::DOUBLE-.674374031906)<1e-8
 AND abs(estimates[18].estimate+1.06100365332)<1e-8 AND abs(estimates[18].conf_low+3.69232768357)<1e-8
 AND abs((report->>'$.diagnostics.rows[0].leverage')::DOUBLE-.0554163231673)<1e-9
 AND abs((report->>'$.diagnostics.rows[0].cooks_distance')::DOUBLE-.00026112223632)<1e-10,
 'Interaction OK',error('OLS interaction mismatch')) FROM fullfit;
SELECT IF(tested_block=3 AND block_f.df1=2 AND block_f.df2=305
 AND abs(block_f.statistic-34.377551480138)<1e-8 AND abs(block_f.p/3.4370673282918e-14-1)<1e-7,
 'Factor OK',error('OLS factor mismatch')) FROM adjusted;
SELECT IF(abs(estimates[2].estimate-2.1)<1e-10 AND abs(block_f.statistic-49)<1e-9,
 'Simple OK',error('simple mismatch')) FROM ml_stat_fit_ols(['x'],[[]],[[1],[2],[3],[4],[5]],[2,5,5,8,11]);
