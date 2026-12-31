CREATE TEMP TABLE km_reports AS SELECT id, ml_km_summary(arg)::JSON r FROM (VALUES
 (1,'{"time":[1,1,2,3],"event":[1,0,0,1]}'),(2,'{"time":[1,2],"event":[0,0]}'),(3,NULL)) t(id,arg);
SELECT CASE WHEN countif(id=1 AND (r->>'first_at_half')::DOUBLE=3
 AND (r->>'$.curve[0].risk')::INT=4 AND (r->>'$.curve[0].censored')::INT=1
 AND (r->>'$.curve[1].risk')::INT=2 AND (r->>'$.curve[1].survival')::DOUBLE=0.75
 AND abs((r->>'$.curve[1].se')::DOUBLE-sqrt(3.0)/8)<1e-12
 AND (r->>'$.curve[2].survival')::DOUBLE=0 AND (r->>'$.curve[2].lower') IS NULL)=1
 AND countif(id=2 AND (r->>'first_at_half') IS NULL AND (r->>'$.curve[1].lower')::DOUBLE=1)=1
 AND countif(id=3 AND r IS NULL)=1 THEN 'KM risk table OK' ELSE error('KM failed') END FROM km_reports;
-- One tied group, event fraction exposed = 2/3 vs 1/2 in risk set.
CREATE TEMP TABLE cox_reports AS SELECT ml_cox_summary('{"time":[1,1,1,1],"event":[1,1,1,0],"x":[[1],[1],[0],[0]]}')::JSON r;
SELECT CASE WHEN abs((r->>'$.terms[0].beta')::DOUBLE-ln(2))<1e-9
 AND abs((r->>'$.terms[0].hr')::DOUBLE-2)<1e-9
 AND abs((r->>'$.terms[0].se')::DOUBLE-sqrt(1.5))<1e-9
 THEN 'Cox Breslow OK' ELSE error('Cox failed') END FROM cox_reports;
