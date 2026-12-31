-- Synthetic right-censored subjects in deliberately shuffled order.
CREATE TEMP TABLE cohort AS SELECT * FROM (VALUES
 (3,'A',1,0),(6,'A',3,1),(1,'B',0,0),(2,'A',1,1),(5,'B',2,0),(4,'A',2,0)
) s(id,g,t,e);
CREATE TEMP TABLE curves AS SELECT * FROM ml_stat_km_grouped(
 (SELECT list(g ORDER BY id) FROM cohort), (SELECT list(t ORDER BY id) FROM cohort),
 (SELECT list(e ORDER BY id) FROM cohort), [4,0,1,1.5,3]);
-- R survival 3.5-8 summary(survfit(Surv(t,e)~g,conf.type='log'),times=...,extend=TRUE).
SELECT CASE WHEN count(*)=12 AND count(DISTINCT (arm,t))=12
 AND countif(requested)=10 AND countif(observed)=5 AND countif(beyond_followup)=3
 AND countif(arm='A' AND first_at_half=3 AND n=4)=6
 AND countif(arm='A' AND t=0 AND risk=4 AND survival=1 AND se=0 AND lower=1 AND upper=1)=1
 AND countif(arm='A' AND t=1 AND observed AND requested AND risk=4 AND events=1 AND censored=1)=1
 AND countif(arm='A' AND t IN (1,1.5,2) AND survival=0.75 AND abs(se-sqrt(3.0)/8)<1e-12
             AND abs(lower-0.425932268497982)<1e-12 AND upper=1)=3
 AND countif(arm='A' AND t=1.5 AND NOT observed AND events=0 AND censored=0 AND risk=2)=1
 AND countif(arm='A' AND t=2 AND NOT requested AND observed AND risk=2 AND censored=1)=1
 AND countif(arm='A' AND t>=3 AND survival=0 AND se IS NULL AND lower IS NULL AND upper IS NULL)=2
 AND countif(arm='B' AND n=2 AND survival=1 AND first_at_half IS NULL)=6
 AND countif(arm='B' AND t=0 AND risk=2 AND censored=1)=1
 AND countif(beyond_followup AND risk=0 AND NOT observed)=3
 THEN 'KM grouped OK' ELSE error('KM curve mismatch') END AS result FROM curves;
