-- rmda cohort convention uses strict exceedance, including at zero.
SELECT IF(count(*)=4 AND countif(high_risk=CASE threshold WHEN 0 THEN 750 WHEN .5 THEN 250 ELSE 0 END
 AND with_event=IF(threshold=0,500,0) AND without_event=high_risk-with_event AND n=4)=4,
 'Binary impact OK',error('binary impact mismatch'))
FROM ml_stat_binary_cic([0,1,1,0],[0,.5,.5,.8],[0,.5,.8,1]);
SELECT IF(count(*)=2 AND countif(threshold=.4 AND high_risk=75 AND with_event=75)=1
 AND countif(threshold=.5 AND selected=2 AND high_risk=50 AND with_event IS NULL AND without_event IS NULL)=1,
 'AJ impact OK',error('AJ impact mismatch')) FROM ml_stat_survival_cic([1,2,3,4],[1,0,1,0],[.8,.7,.5,.1],3,[.4,.5],100);
SELECT IF(count(*)=1 AND countif(n=3 AND excluded_n=1 AND selected=1 AND abs(with_event-1000./3)<1e-10)=1,
 'Complete impact OK',error('complete impact mismatch')) FROM ml_stat_survival_cic([1,2,3,4],[1,0,1,0],[.8,.7,.5,.1],3,[.5],1000,1,'complete_case');
SELECT IF(count(*)=1 AND countif(high_risk=600 AND with_event=200 AND without_event=400)=1,
 'Competing impact OK',error('competing impact mismatch')) FROM ml_stat_survival_cic([1,2,3,4],[1,3,0,3],[.9,.8,.7,.1],3,[.5],800,3);
SELECT IF(count(*)=1 AND countif(high_risk=500 AND with_event=0 AND without_event=500)=1,
 'No events OK',error('zero-event mismatch')) FROM ml_stat_binary_cic([0,0],[0,1],[0]);
SELECT IF(count(*)=1 AND countif(high_risk=0 AND with_event=0 AND without_event=0)=1,
 'Empty selection OK',error('empty mismatch')) FROM ml_stat_binary_cic([1,1],[1,1],[1]);
