-- R cmprsk 2.2-11 cuminc, rho=0. Check both causes with two and three arms.
WITH observed AS (
 SELECT * FROM ml_stat_gray_test([0,1,1,2,3,3,1,2,3,4],[1,1,2,0,0,2,0,1,0,0],['A','A','A','A','A','A','B','B','B','B']) UNION ALL SELECT * FROM ml_stat_gray_test([1,1,2,3,1,2,2,3,1,1,2,4],[1,1,2,0,2,1,0,2,0,2,1,1],['A','A','A','A','B','B','B','B','C','C','C','C'])
), expected(df,cause,x,p) AS (VALUES
 (1,1,0.10576660439729903,0.74501625302148722), (1,2,1.51542055206298043,0.21831381776083270),
 (2,1,1.08185482072796058,0.58220805613565974), (2,2,0.80297121135432481,0.66932495410985604))
SELECT CASE WHEN count(*)=4 AND countif(status='ok' AND abs(statistic-x)<1e-11 AND abs(p_value-p)<1e-11)=4
 THEN 'Gray tests OK' ELSE error('Gray mismatch') END FROM observed FULL JOIN expected USING(df,cause);
SELECT CASE WHEN count(*)=2 AND countif(status='singular' AND statistic IS NULL AND p_value IS NULL)=2
 THEN 'Gray singular OK' ELSE error('Gray singular mismatch') END
FROM ml_stat_gray_test([1,2,3,4],[0,0,1,2],['a','a','b','b']);
