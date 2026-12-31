-- Three events and one censor at t=1. Both remaining subjects censored at t=3.
CREATE TEMP TABLE simple AS SELECT * FROM ml_stat_fit_cox(['x'],[1,1,1,1,3,3],[1,1,1,0,0,0],[[1],[1],[0],[0],[1],[0]]);
SELECT CASE WHEN abs(model.beta[1]-ln(2))<1e-10 AND model.baseline[1].risk=6
 AND model.baseline[1].events=3 AND model.baseline[2].risk=2 AND model.baseline[2].events=0
 AND abs(model.baseline[1].hazard-1.0/3)<1e-10
 AND model.baseline[1].hazard=model.baseline[2].hazard
 THEN 'Breslow baseline OK' ELSE error('baseline mismatch') END AS result FROM simple;
SELECT CASE WHEN count(*)=10 AND countif(t=0 AND survival=1 AND cumulative_hazard=0)=2
 AND countif(t>0 AND abs(survival-exp(-row_id/3.0))<1e-10)=8
 AND countif(beyond_followup AND t=4)=2 AND countif(beyond_followup)=2
 THEN 'Cox time grid OK' ELSE error('grid mismatch') END AS result
FROM ml_stat_score_cox((SELECT model FROM simple),['x'],[[0],[1]],[1,0,2,3,4]);
-- R survival 3.5-8 coxph(ties='breslow'), basehaz(centered=FALSE), survfit(newdata=...).
CREATE TEMP TABLE cohort AS SELECT [1, 5, 15, 11, 12, 4, 1, 3, 6, 14, 14, 2, 3, 8, 5, 10, 5, 5, 11, 2, 6, 10, 14, 12, 8, 7, 9, 3, 11, 9, 3, 8, 14, 10, 13, 13, 5, 2, 9, 14, 11, 15, 9, 15, 2, 11, 13, 4, 10, 1, 3, 13, 14, 1, 4, 5, 3, 10, 15, 13] AS ts,[0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0] AS es,[[2, 1], [-2, 1], [2, 0], [2, 0], [1, 0], [0, 0], [-3, 1], [-2, 1], [-2, 1], [-1, 1], [3, 0], [-3, 0], [1, 1], [-1, 1], [-3, 0], [1, 0], [0, 1], [3, 1], [-3, 1], [1, 0], [-3, 0], [0, 0], [-3, 1], [2, 0], [2, 1], [-2, 0], [-3, 0], [-2, 0], [2, 1], [1, 1], [0, 0], [0, 0], [-2, 1], [-3, 1], [1, 1], [0, 0], [-1, 1], [-1, 1], [3, 0], [3, 1], [0, 0], [-3, 0], [-1, 1], [-2, 1], [1, 0], [2, 1], [3, 0], [1, 0], [-3, 0], [-1, 1], [-3, 1], [0, 0], [1, 0], [-3, 1], [-2, 1], [-3, 1], [1, 0], [-1, 0], [2, 0], [-2, 0]] AS xs;
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_cox(['a','b'],(SELECT ts FROM cohort),
 (SELECT es FROM cohort),(SELECT xs FROM cohort));
CREATE TEMP TABLE predictions AS SELECT * FROM ml_stat_score_cox((SELECT model FROM fitted),
 ['a','b'],[[0,0],[-1,1],[2,1],[1,0]],[1,15]);
SELECT CASE WHEN count(*)=8 AND countif(abs(baseline_cumulative_hazard-h0)<1e-9
 AND abs(cumulative_hazard-h)<1e-9 AND abs(survival-s)<1e-9)=8
 THEN 'Cox reference OK' ELSE error('R mismatch') END AS result FROM predictions
JOIN (VALUES
 (1,1,0.015294159642965,0.015294159642965,0.984822202043266),
 (2,1,0.015294159642965,0.0174305949834072,0.982720439026595),
 (3,1,0.015294159642965,0.011554220964284,0.988512272706184),
 (4,1,0.015294159642965,0.0133352687151346,0.986753252061061),
 (1,15,0.982840823163155,0.982840823163155,0.374246419387456),
 (2,15,0.982840823163155,1.12013348373773,0.326236244483188),
 (3,15,0.982840823163155,0.742503040941474,0.475921173220875),
 (4,15,0.982840823163155,0.856957609116722,0.424451467190972)) expected(row_id,t,h0,h,s) USING(row_id,t);

-- Three deaths share a time with one censor. No further events occur.
CREATE TEMP TABLE tied AS from ml_stat_fit_cox(['x'],[1,1,1,1,3,3],[1,1,1,0,0,0],[[1],[1],[0],[0],[1],[0]],ties:='efron');
SELECT IF(model.kind='cox-efron-v1' AND (report->>'ties')='efron'
 AND abs(model.beta[1]-0.85296752655707775)<1e-9
 AND abs(model.baseline[1].hazard-0.38256770260505413)<1e-9
 AND model.baseline[2].hazard=model.baseline[1].hazard,
 'Efron ties OK',error('Efron tied risk set')) AS result FROM tied;
CREATE TEMP TABLE ef AS FROM ml_stat_fit_cox(['a','b'],(SELECT ts FROM cohort),
 (SELECT es FROM cohort),(SELECT xs FROM cohort),ties:='efron');
CREATE TEMP TABLE ef_scores AS FROM ml_stat_score_cox((SELECT model FROM ef),['a','b'],[[0,0],[-1,1],[2,1],[1,0]],range(1,16));
-- survival 3.5-8 coxph(ties='efron'), basehaz(centered=FALSE), survfit for (-1,1).
SELECT IF(count(*)=15 AND countif(abs(baseline_cumulative_hazard-h0)<1e-9
 AND abs(cumulative_hazard-h)<1e-9 AND abs(survival-s)<1e-9)=15,
 'Efron curve OK', error('Efron R mismatch')) AS result
FROM (FROM ef_scores WHERE row_id=2) FULL JOIN (VALUES
 (2,1,0.015334283473830979,0.017376210446899139,0.9827738852754998),
 (2,2,0.031905558652390295,0.036154131525997654,0.96449162346031281),
 (2,3,0.086733895799839283,0.098283459339290974,0.90639194207550833),
 (2,4,0.1070939077674935,0.12135462880443713,0.88571980213702839),
 (2,5,0.12885951322356926,0.14601856185056733,0.86414166296735817),
 (2,6,0.15458925389420305,0.17517449792022818,0.83931055004475219),
 (2,7,0.18232602893560501,0.20660472686181508,0.81334107833783897),
 (2,8,0.21111460884971864,0.2392268199585483,0.78723630121535881),
 (2,9,0.24250854920786433,0.27480120563828914,0.75972313689021354),
 (2,10,0.31655410396670458,0.35870673303660078,0.6985791915118682),
 (2,11,0.31655410396670458,0.35870673303660078,0.6985791915118682),
 (2,12,0.43780593216218949,0.49610456368134986,0.60889796913084981),
 (2,13,0.57326239440838944,0.64959853021713265,0.52225540444243346),
 (2,14,0.77589445172038585,0.87921325444928655,0.41510936869432108),
 (2,15,1.0068062145958367,1.1408734352614971,0.31953980256307385)) expected(row_id,t,h0,h,s) USING(row_id,t);
