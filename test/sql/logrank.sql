-- Synthetic ties and censoring. References from survival 3.5-8 survdiff.
CREATE TEMP TABLE subjects AS SELECT * FROM (VALUES
 (1,4,0,'A'),
 (2,5,0,'B'),
 (3,9,0,'C'),
 (4,4,1,'A'),
 (5,12,1,'B'),
 (6,8,0,'C'),
 (7,2,0,'A'),
 (8,10,1,'B'),
 (9,3,1,'C'),
 (10,1,1,'A'),
 (11,1,0,'B'),
 (12,6,0,'C'),
 (13,9,1,'A'),
 (14,7,1,'B'),
 (15,1,0,'C'),
 (16,10,1,'A'),
 (17,7,0,'B'),
 (18,8,0,'C'),
 (19,12,0,'A'),
 (20,4,1,'B'),
 (21,9,0,'C'),
 (22,4,0,'A'),
 (23,1,0,'B'),
 (24,5,0,'C'),
 (25,4,1,'A'),
 (26,7,0,'B'),
 (27,2,0,'C'),
 (28,7,0,'A'),
 (29,10,1,'B'),
 (30,10,0,'C'),
 (31,4,1,'A'),
 (32,5,0,'B'),
 (33,2,0,'C'),
 (34,12,1,'A'),
 (35,10,0,'B'),
 (36,3,0,'C')) s(id,t,e,g);
CREATE TEMP TABLE reports AS
WITH args AS (SELECT list(t ORDER BY id) AS times, list(e ORDER BY id) AS events,
 list(g ORDER BY id) AS labels FROM subjects)
SELECT rho, ml_logrank(CASE WHEN rho IS NOT NULL THEN
 json_object('time',times,'event',events,'group',labels,'rho',rho)::VARCHAR END)::JSON AS r
FROM args CROSS JOIN (VALUES (0),(1),(NULL)) w(rho);
SELECT CASE WHEN countif(rho=0 AND (r->>'df')::INT=2 AND abs((r->>'chisq')::DOUBLE-1.9383043445243848)<1e-10
 AND abs((r->>'p')::DOUBLE-0.3794045715012418)<1e-10 AND (r->>'$.groups[0].observed')::DOUBLE=7)=1
 AND countif(rho=1 AND abs((r->>'chisq')::DOUBLE-2.2080242823717335)<1e-10
 AND abs((r->>'p')::DOUBLE-0.33153823349312905)<1e-10)=1
 AND countif(rho IS NULL AND r IS NULL)=1 THEN 'Logrank OK' ELSE error('group test failed') END FROM reports;
