-- Same cohort, two estimators. A censor at the horizon is removed only in complete_case.
WITH g AS (FROM ml_stat_survival_calibration([1,2,3,4,1,2,3,4],[1,0,1,0,0,1,1,0],[0,.1,.2,.5,.6,.7,.8,1],3,2))
SELECT CASE WHEN count(*)=2 AND countif(n=4 AND excluded_n=0 AND events=2 AND at_risk=2
 AND abs(mean_predicted-IF(bin=1,0.2,0.775))<1e-12 AND abs(mean_observed-IF(bin=1,0.625,2./3))<1e-12
 AND abs(se_observed-IF(bin=1,0.39528470752104755,0.37267799624996517))<1e-12)=2
 THEN 'AJ calibration OK' ELSE error('AJ calibration mismatch') END AS result FROM g;
SELECT CASE WHEN count(*)=2 AND countif(n=3 AND excluded_n=2 AND abs(mean_observed-2./3)<1e-12
 AND abs(se_observed-1./3)<1e-12 AND abs(mean_predicted-IF(bin=1,0.7/3,2.5/3))<1e-12)=2
 THEN 'Complete cases OK' ELSE error('complete case mismatch') END AS result
FROM ml_stat_survival_calibration([1,2,3,4,1,2,3,4],[1,0,1,0,0,1,1,0],[0,.1,.2,.5,.6,.7,.8,1],3,2,'equal_width',1,'complete_case');
SELECT CASE WHEN count(*)=2 AND countif(bin=1 AND mean_observed IS NULL AND calibration_gap IS NULL AND at_risk=0)=1
 AND countif(bin=2 AND abs(mean_observed-1./3)<1e-12 AND target=3)=1
 THEN 'Bin follow-up OK' ELSE error('unsupported bin') END AS result
FROM ml_stat_survival_calibration([1,2,3,4,5,6],[3,1,0,3,1,0],[.1,.1,.1,.8,.8,.8],4,2,'equal_width',3);
SELECT CASE WHEN count(*)=1 AND countif(mean_observed=0.25 AND abs(se_observed-sqrt(5./72))<1e-12 AND competing=1 AND calibration_gap=0)=1
 THEN 'Competing cause OK' ELSE error('competition mismatch') END AS result
FROM ml_stat_survival_calibration([1,2,3,4],[1,3,0,3],[.1,.2,.3,.4],3,1,'equal_width',3);
SELECT CASE WHEN count(*)=1 AND countif(bin=2 AND n=4 AND mean_observed=0 AND binning_used='equal_width')=1
 THEN 'Tied risk fallback OK' ELSE error('tied risk mismatch') END AS result
FROM ml_stat_survival_calibration([1,2,3,4],[0,0,0,0],[.5,.5,.5,.5],2,4);
SELECT CASE WHEN count(*)=1 AND countif(n=1 AND excluded_n=1 AND se_observed IS NULL AND mean_observed=1)=1
 THEN 'Horizon censor OK' ELSE error('horizon mismatch') END AS result
FROM ml_stat_survival_calibration([2,2],[0,1],[0,1],2,2,'quantile',1,'complete_case');
