-- Reference quantiles from R survival::survfit using the same subject indices.
SELECT IF(count(*)=404 AND count(DISTINCT (replicate,position_id))=404
 AND list(subject_id ORDER BY position_id) FILTER(replicate=0)=[1,2,3,4]
 AND list(subject_id ORDER BY position_id) FILTER(replicate=1)=[1,3,2,1]
 AND countif(subject_id BETWEEN 1 AND 4)=404,'Draws OK',error('bootstrap index mismatch')) FROM ml_stat_bootstrap_rows(4,100,42);
SELECT IF(count(*)=4 AND countif(metric='model' AND threshold=.5 AND estimate=0 AND valid=195 AND failed=5
 AND abs(lower_ci+.625)<1e-12 AND abs(upper_ci-.54)<1e-12)=1,'DCA limits OK',error('DCA limits mismatch'))
FROM ml_stat_bootstrap_dca([1,2,3,4,1,2,3,4],[1,0,1,0,0,1,1,0],[0,.1,.2,.5,.6,.7,.8,1],3,[0,.5],200,42);
SELECT IF(count(*)=6 AND countif(metric='high_risk' AND valid=200 AND failed=0)=2
 AND countif(metric='with_event' AND threshold=.5 AND valid=175 AND abs(estimate-500./3)<1e-10
 AND lower_ci=0 AND abs(upper_ci-489.0625)<1e-10)=1,'Impact limits OK',error('impact limits mismatch'))
FROM ml_stat_bootstrap_cic([1,2,3,4,1,2,3,4],[1,3,0,3,0,3,1,0],[0,.1,.2,.5,.6,.7,.8,1],3,[0,.5],200,42,3);
SELECT IF(count(*)=6 AND countif(bin=1 AND metric='calibration_gap' AND abs(estimate-.425)<1e-12 AND valid=174
 AND abs(lower_ci+.435)<1e-12 AND abs(upper_ci-.925)<1e-12)=1
 AND countif(bin=1 AND metric='mean_predicted' AND valid=199)=1,'Calibration limits OK',error('calibration limits mismatch'))
FROM ml_stat_bootstrap_calibration([1,2,3,4,1,2,3,4],[1,0,1,0,0,1,1,0],[0,.1,.2,.5,.6,.7,.8,1],3,2);
SELECT IF(count(*)=2 AND countif(valid<100 AND lower_ci IS NULL AND upper_ci IS NULL AND requested=valid+failed)=2,
 'Sparse draws OK',error('sparse limits mismatch')) FROM ml_stat_bootstrap_dca([1,2],[1,0],[.3,.9],2,[0],100,7);
