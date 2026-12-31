-- cmprsk 2.2-11 predict.crr, failcode=3. Last target at 5, follow-up ends at 6.
CREATE TEMP TABLE trained AS FROM ml_stat_fit_fine_gray(['x0','x1'],[1,1,1,2,2,2,3,3,4,4,5,6],[1,0,3,3,1,0,1,3,0,1,3,1],[[0,1],[1,2],[0,-1],[1,0],[1,-1],[1,1],[0,0],[0,1],[1,0],[1,2],[0,0],[0,-1]],3);
SELECT CASE WHEN report.target=3 AND report.events=4 AND report.terms[1].beta=model.beta[1]
 AND model.followup=6 AND model.times=[1,2,3,5] THEN 'Fine-Gray fit OK' ELSE error('invalid model') END FROM trained;
CREATE TEMP TABLE original AS FROM ml_stat_score_fine_gray((SELECT model FROM trained),['x0','x1'],[[0,0],[1,-1]]);
WITH expected(row_id,t,y) AS (VALUES
 (1,1,0.10858519118292487),(1,2,0.22611410937886989),(1,3,0.34411584938958617),(1,5,0.48525079334925381),
 (2,1,0.06745269912511942),(2,2,0.14421364929660818),(2,3,0.22605016439164050),(2,5,0.33199586753713917))
SELECT CASE WHEN count(*)=8 AND countif(target=3 AND NOT beyond_followup AND abs(cif-y)<1e-9)=8
 THEN 'predict.crr OK' ELSE error('Fine-Gray prediction mismatch') END
FROM original FULL JOIN expected USING(row_id,t);
SELECT CASE WHEN count(*)=6 AND countif(t<1 AND cif=0)=2 AND countif(t=2.5 AND abs(cif-0.22611410937886989)<1e-9)=1
 AND countif(t>=5 AND abs(cif-0.48525079334925381)<1e-9)=3 AND countif(beyond_followup=(t>6))=6
 THEN 'Fine-Gray time grid OK' ELSE error('Fine-Gray grid mismatch') END
FROM ml_stat_score_fine_gray((SELECT model FROM trained),['x0','x1'],[[0,0]],[7,0,0.5,2.5,5,6]);
