-- R survival::coxph (Breslow), basehaz, rms 6.7-1 groupkm and Hmisc cut2.
CREATE TEMP TABLE cohort AS SELECT [1, 5, 15, 11, 12, 4, 1, 3, 6, 14, 14, 2, 3, 8, 5, 10, 5, 5, 11, 2, 6, 10, 14, 12, 8, 7, 9, 3, 11, 9, 3, 8, 14, 10, 13, 13, 5, 2, 9, 14, 11, 15, 9, 15, 2, 11, 13, 4, 10, 1, 3, 13, 14, 1, 4, 5, 3, 10, 15, 13] AS followup,[0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0] AS outcomes,[[2, 1], [-2, 1], [2, 0], [2, 0], [1, 0], [0, 0], [-3, 1], [-2, 1], [-2, 1], [-1, 1], [3, 0], [-3, 0], [1, 1], [-1, 1], [-3, 0], [1, 0], [0, 1], [3, 1], [-3, 1], [1, 0], [-3, 0], [0, 0], [-3, 1], [2, 0], [2, 1], [-2, 0], [-3, 0], [-2, 0], [2, 1], [1, 1], [0, 0], [0, 0], [-2, 1], [-3, 1], [1, 1], [0, 0], [-1, 1], [-1, 1], [3, 0], [3, 1], [0, 0], [-3, 0], [-1, 1], [-2, 1], [1, 0], [2, 1], [3, 0], [1, 0], [-3, 0], [-1, 1], [-3, 1], [0, 0], [1, 0], [-3, 1], [-2, 1], [-3, 1], [1, 0], [-1, 0], [2, 0], [-2, 0]] AS design;
CREATE TEMP TABLE calibrated AS FROM ml_stat_calibrate_cox((SELECT followup FROM cohort),
 (SELECT outcomes FROM cohort),(SELECT design FROM cohort),9,20,200,42);
WITH expected(bin,size0,p,k,v,adjusted) AS (VALUES
 (1,16,.70240188321306762,.64453125,154,.73166297304089145),
 (2,21,.76139953412058048,.80522875816993456,181,.81655194700252243),
 (3,23,.82784299764715419,.83125,182,.77739045791970551))
SELECT IF(count(*)=3 AND countif(n=size0 AND abs(predicted-p)<1e-10 AND abs(apparent-k)<1e-10
 AND ideal=predicted AND valid=v AND valid+excluded_fits+unpaired=requested AND requested=200
 AND abs(corrected-adjusted)<1e-9 AND abs(mean_optimism-(k-adjusted))<1e-9)=3,
 'KM correction OK',error('Cox calibration mismatch')) FROM calibrated FULL JOIN expected USING(bin);
SELECT IF(count(*)=2 AND countif(excluded_fits=47 AND valid=IF(bin=1,53,29) AND corrected IS NULL)=2,
 'Sparse correction OK',error('sparse correction mismatch')) FROM ml_stat_calibrate_cox([1,2,3,4,5,6,7,8],[1,1,1,1,1,0,0,0],[[1],[0],[0],[1],[1],[0],[1],[0]],6,4,100);
SELECT IF(count(*)=4 AND countif(series='ideal' AND x=y AND x=point_id)=2
 AND countif(series IN ('apparent','corrected') AND x=1 AND y=1)=2,
 'Diagonal OK',error('diagonal mismatch')) FROM ml_stat_cox_calibration_points((SELECT followup FROM cohort),
 (SELECT outcomes FROM cohort),(SELECT design FROM cohort),.5,20,100);

-- Same indices, R coxph(ties="efron"), concordance(reverse=TRUE), basehaz and groupkm.
SELECT IF(valid=200 AND requested=200 AND abs(mean_optimism-.064814641075995161)<1e-12
 AND abs(corrected_c-.548221662554367883)<1e-12,'Efron C OK',error('Efron C mismatch'))
FROM ml_stat_validate_cox((SELECT followup FROM cohort),(SELECT outcomes FROM cohort),(SELECT design FROM cohort),ties:='efron');
CREATE TEMP TABLE ef AS FROM ml_stat_calibrate_cox((SELECT followup FROM cohort),(SELECT outcomes FROM cohort),(SELECT design FROM cohort),9,20,200,42,'efron');
WITH expected(bin,p,v,y) AS (VALUES
 (1,.70076343939205155,156,.72794976287836388),
 (2,.76057541667322526,182,.81443291895713099),
 (3,.82725255678015075,182,.77578697561389531))
SELECT IF(count(*)=3 AND countif(valid=v AND abs(predicted-p)<1e-10 AND abs(corrected-y)<1e-9)=3,
 'Efron KM OK',error('Efron KM mismatch')) FROM ef FULL JOIN expected USING(bin);
WITH pts AS (FROM ml_stat_cox_calibration_points((SELECT followup FROM cohort),(SELECT outcomes FROM cohort),(SELECT design FROM cohort),9,20,ties:='efron'))
SELECT IF(count(*)=3 AND countif(abs(x-predicted)<1e-10 AND abs(y-corrected)<1e-9)=3,
 'Efron points OK',error('Efron points mismatch')) FROM pts JOIN ef ON point_id=bin WHERE series='corrected';
