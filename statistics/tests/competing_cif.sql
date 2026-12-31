-- cmprsk 2.2-11 cuminc, including time zero and an absent cause in B.
CREATE TEMP TABLE actual AS SELECT row_number() OVER () AS seq,* FROM ml_stat_cif_points([0,1,1,2,3,3,1,2,3,4],[1,1,2,0,0,2,0,1,0,0],['A','A','A','A','A','A','B','B','B','B']);
WITH expected(seq,series,t,y) AS (VALUES
(1,'A 1',0,0::DOUBLE),
(2,'A 1',0,0::DOUBLE),
(3,'A 1',0,0.16666666666666666::DOUBLE),
(4,'A 1',1,0.16666666666666666::DOUBLE),
(5,'A 1',1,0.33333333333333337::DOUBLE),
(6,'A 1',3,0.33333333333333337::DOUBLE),
(7,'B 1',0,0::DOUBLE),
(8,'B 1',2,0::DOUBLE),
(9,'B 1',2,0.33333333333333331::DOUBLE),
(10,'B 1',4,0.33333333333333331::DOUBLE),
(11,'A 2',0,0::DOUBLE),
(12,'A 2',1,0::DOUBLE),
(13,'A 2',1,0.16666666666666669::DOUBLE),
(14,'A 2',3,0.16666666666666669::DOUBLE),
(15,'A 2',3,0.41666666666666669::DOUBLE),
(16,'A 2',3,0.41666666666666669::DOUBLE),
(17,'B 2',0,0::DOUBLE),
(18,'B 2',4,0::DOUBLE))
SELECT CASE WHEN count(*)=18 AND countif(ID=series AND "Time"=t AND abs(CIF-y)<1e-12)=18
 THEN 'CIF points OK' ELSE error('CIF point mismatch') END AS result
FROM actual FULL JOIN expected USING(seq);
CREATE TEMP TABLE detail AS FROM ml_stat_competing_cif([0,1,1,2,3,3,1,2,3,4],[1,1,2,0,0,2,0,1,0,0],['A','A','A','A','A','A','B','B','B','B']);
SELECT CASE WHEN count(*)=16 AND countif(arm='A' AND cause=2 AND t=3 AND risk=2 AND censored=1
 AND events=1 AND abs(cif-5.0/12)<1e-12 AND abs(s_before-0.5)<1e-12)=1
 AND countif(arm='B' AND cause=2 AND cif=0)=4
 AND countif(cif<cif_before OR cif<0 OR cif>1)=0
 THEN 'CIF risk sets OK' ELSE error('risk set mismatch') END AS result FROM detail;
SELECT CASE WHEN count(*)=8 AND countif(abs(total-1)<1e-12)=8 THEN 'CIF mass OK'
 ELSE error('probability mass mismatch') END AS result
FROM (SELECT arm,t,sum(cif)+max(survival) AS total FROM detail GROUP BY arm,t);
SELECT CASE WHEN count(*)=4 AND countif(arm='c' AND cif=0 AND survival=1)=2
 AND countif(arm='a' AND survival=0 AND cif=0.5 AND competing=1)=2
 THEN 'CIF sparse codes OK' ELSE error('sparse cause mismatch') END AS result
FROM ml_stat_competing_cif([1,1,2],[3,9,0],['a','a','c']);
-- Independent survival::survfit multi-state reference for the risk denominator.
SELECT CASE WHEN list(risk ORDER BY t)=[4,2,1] AND list(cif ORDER BY t)=[0.25,0.25,0.75]
 THEN 'CIF denominators OK' ELSE error('risk denominator mismatch') END AS result
FROM ml_stat_competing_cif([1,1,2,3],[1,2,0,1],['A','A','A','A']) WHERE cause=1;

SELECT CASE WHEN count(*)=16 AND countif(arm='A' AND cause=2 AND t=3 AND abs(variance-1/12)<1e-12
 AND abs(variance_before-0.02888888888888889)<1e-12)=1
 AND countif(arm='B' AND cause=2 AND variance=0)=4 AND countif(abs(std_error*std_error-variance)<1e-12)=16
 AND countif(arm='B' AND cause=1 AND t>=2 AND abs(variance-1/9)<1e-12)=3
 THEN 'CIF variance OK' ELSE error('CIF variance mismatch') END AS result FROM ml_stat_cif_variance([0,1,1,2,3,3,1,2,3,4],[1,1,2,0,0,2,0,1,0,0],['A','A','A','A','A','A','B','B','B','B']);
SELECT CASE WHEN countif(arm='A' AND cause=1 AND t=1 AND abs(variance-1/12)<1e-12)=1
 AND countif(arm='C' AND cause=1 AND t=2 AND abs(variance-0.15625)<1e-12)=1
 THEN 'CIF tied variance OK' ELSE error('tied variance mismatch') END AS result FROM ml_stat_cif_variance([1,1,2,3,1,2,2,3,1,1,2,4],[1,1,2,0,2,1,0,2,0,2,1,1],['A','A','A','A','B','B','B','B','C','C','C','C']);
