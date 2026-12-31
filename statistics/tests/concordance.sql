-- R survival 3.5-8, timewt="n", timefix=FALSE. Synthetic subjects.
SELECT CASE WHEN concordant=8 AND discordant=1 AND tied_score=1 AND tied_both=1
 AND tied_time=0 AND comparable=10 AND abs(c_index-0.85)<1e-12 AND abs(se-0.13874436925511607)<1e-12
 THEN 'Risk OK' ELSE error('risk direction or ties') END
FROM ml_stat_harrell_c([1,1,1,2,2,3],[1,1,0,1,0,0],[3,3,2,1,1,2]);
SELECT CASE WHEN concordant=1 AND discordant=8 AND abs(c_index-0.15)<1e-12
 THEN 'Survival OK' ELSE error('survival direction') END
FROM ml_stat_harrell_c([1,1,1,2,2,3],[1,1,0,1,0,0],[3,3,2,1,1,2],'survival');
SELECT CASE WHEN comparable=0 AND tied_time=2 AND tied_both=1 AND c_index IS NULL AND se IS NULL
 THEN 'Undefined OK' ELSE error('no comparable pairs') END FROM ml_stat_harrell_c([1,1,1],[1,1,1],[1,1,2]);
SELECT CASE WHEN c_index=0.5 AND se=0 AND tied_score=3 THEN 'Equal scores OK' ELSE error('constant') END
FROM ml_stat_harrell_c([1,2,3],[1,1,0],[1,1,1]);
-- Fit once, then score both cohorts using the same model. R coxph(ties="breslow").
CREATE TEMP TABLE trained AS FROM ml_stat_fit_cox(['a','b'],[1,5,15,11,12,4,1,3,6,14,14,2,3,8,5,10,5,5,11,2,6,10,14,12,8,7,9,3,11,9,3,8,14,10,13,13,5,2,9,14,11,15,9,15,2,11,13,4,10,1,3,13,14,1,4,5,3,10,15,13],[0,0,0,0,1,1,1,0,1,0,0,1,1,0,0,0,1,0,0,0,0,0,0,1,1,1,0,1,0,0,0,0,1,1,0,1,0,0,1,0,0,0,0,1,0,0,0,0,0,0,1,1,1,0,0,0,0,1,0,0],[[2,1],[-2,1],[2,0],[2,0],[1,0],[0,0],[-3,1],[-2,1],[-2,1],[-1,1],[3,0],[-3,0],[1,1],[-1,1],[-3,0],[1,0],[0,1],[3,1],[-3,1],[1,0],[-3,0],[0,0],[-3,1],[2,0],[2,1],[-2,0],[-3,0],[-2,0],[2,1],[1,1],[0,0],[0,0],[-2,1],[-3,1],[1,1],[0,0],[-1,1],[-1,1],[3,0],[3,1],[0,0],[-3,0],[-1,1],[-2,1],[1,0],[2,1],[3,0],[1,0],[-3,0],[-1,1],[-3,1],[0,0],[1,0],[-3,1],[-2,1],[-3,1],[1,0],[-1,0],[2,0],[-2,0]]);
CREATE TEMP TABLE training AS FROM ml_stat_harrell_c([1, 5, 15, 11, 12, 4, 1, 3, 6, 14, 14, 2, 3, 8, 5, 10, 5, 5, 11, 2, 6, 10, 14, 12, 8, 7, 9, 3, 11, 9, 3, 8, 14, 10, 13, 13, 5, 2, 9, 14, 11, 15, 9, 15, 2, 11, 13, 4, 10, 1, 3, 13, 14, 1, 4, 5, 3, 10, 15, 13],[0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0],
 (SELECT list(relative_risk ORDER BY row_id) FROM ml_stat_score_cox((SELECT model FROM trained),['a','b'],[[2, 1], [-2, 1], [2, 0], [2, 0], [1, 0], [0, 0], [-3, 1], [-2, 1], [-2, 1], [-1, 1], [3, 0], [-3, 0], [1, 1], [-1, 1], [-3, 0], [1, 0], [0, 1], [3, 1], [-3, 1], [1, 0], [-3, 0], [0, 0], [-3, 1], [2, 0], [2, 1], [-2, 0], [-3, 0], [-2, 0], [2, 1], [1, 1], [0, 0], [0, 0], [-2, 1], [-3, 1], [1, 1], [0, 0], [-1, 1], [-1, 1], [3, 0], [3, 1], [0, 0], [-3, 0], [-1, 1], [-2, 1], [1, 0], [2, 1], [3, 0], [1, 0], [-3, 0], [-1, 1], [-3, 1], [0, 0], [1, 0], [-3, 1], [-2, 1], [-3, 1], [1, 0], [-1, 0], [2, 0], [-2, 0]],[0])));
CREATE TEMP TABLE validation AS FROM ml_stat_harrell_c([2, 7, 5, 14, 1, 4, 5, 8, 15, 6, 15, 13, 2, 2, 6, 5, 14, 2, 8, 2, 4, 12, 2, 15, 15, 5, 15, 4, 14, 3, 4, 2, 13, 15, 11, 7, 3, 9, 4, 2, 5, 12, 1, 14, 6, 11, 11, 14, 12, 1, 2, 15, 7, 10, 4, 11, 4, 2, 5, 3],[0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0],
 (SELECT list(relative_risk ORDER BY row_id) FROM ml_stat_score_cox((SELECT model FROM trained),['a','b'],[[0, 0], [-3, 1], [-3, 1], [0, 0], [2, 1], [-3, 0], [0, 0], [0, 1], [3, 0], [0, 0], [0, 1], [-2, 0], [-1, 0], [-3, 0], [1, 0], [2, 0], [2, 1], [-1, 0], [1, 1], [-1, 1], [3, 0], [3, 1], [2, 0], [2, 0], [2, 1], [3, 1], [-2, 1], [-2, 1], [1, 0], [-1, 0], [0, 0], [2, 1], [-2, 1], [0, 1], [0, 0], [-1, 0], [3, 1], [2, 1], [-2, 0], [-1, 1], [-3, 1], [2, 0], [3, 0], [3, 0], [1, 1], [-3, 0], [3, 0], [0, 1], [-1, 0], [1, 1], [2, 0], [1, 0], [3, 0], [-1, 1], [3, 1], [1, 0], [0, 1], [-3, 0], [3, 1], [-2, 1]],[0])));
SELECT CASE WHEN comparable=606 AND abs(c_index-0.613036303630363)<1e-12 AND abs(se-0.07703970616577495)<1e-12
 THEN 'Training OK' ELSE error('training mismatch') END FROM training;
SELECT CASE WHEN comparable=840 AND concordant=483 AND discordant=311 AND tied_score=46 AND tied_time=28 AND tied_both=2
 AND abs(c_index-0.60238095238095235)<1e-12 AND abs(se-0.060353315526315954)<1e-12
 THEN 'Validation OK' ELSE error('validation mismatch') END FROM validation;
