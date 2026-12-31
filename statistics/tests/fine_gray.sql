-- cmprsk 2.2-11 crr, positive follow-up, one censoring distribution.
CREATE TEMP TABLE fg AS FROM ml_stat_fine_gray(['x0','x1'],[1,1,1,2,2,2,3,3,4,4,5,6],[1,0,3,3,1,0,1,3,0,1,3,1],[[0,1],[1,2],[0,-1],[1,0],[1,-1],[1,1],[0,0],[0,1],[1,0],[1,2],[0,0],[0,-1]]);
WITH expected(idx,covariate,b,h,s,zz,p,lo,hi) AS (VALUES
 (1,'x0',-0.055914727967402,0.945619767372171,1.10022296680968,-0.050821269555514,0.959467942121384,0.109447300682722,8.17011236336655),
 (2,'x1',0.109792226593470,1.11604616165461,0.503630147536477,0.218001696543629,0.827427789566191,0.415902374016651,2.99483511698860))
SELECT CASE WHEN count(*)=2 AND countif(abs(beta-b)<1e-9 AND abs(shr-h)<1e-9 AND abs(se-s)<1e-9
 AND abs(z-zz)<1e-9 AND abs(p_value-p)<1e-9 AND abs(lower95-lo)<1e-9 AND abs(upper95-hi)<1e-9
 AND abs(inverse_shr*h-1)<1e-9 AND target=1 AND n=12 AND events=5 AND competing=4 AND censored=3
 AND abs(loglik+10.093065760072198)<1e-9 AND abs(lr-0.047267831924561)<1e-9 AND df=2)=2
 THEN 'Fine-Gray inference OK' ELSE error('Fine-Gray mismatch') END AS result
FROM fg FULL JOIN expected USING(idx,covariate);
SELECT CASE WHEN count(*)=2 AND countif(target=3 AND events=4 AND competing=5 AND censored=3
 AND abs(beta-CASE idx WHEN 1 THEN -0.71810638397915 WHEN 2 THEN -0.219790203191386 END)<1e-9
 AND abs(se-CASE idx WHEN 1 THEN 1.07683625559810 WHEN 2 THEN 0.499418493965015 END)<1e-9)=2
 THEN 'Fine-Gray target OK' ELSE error('Fine-Gray target mismatch') END AS result
FROM ml_stat_fine_gray(['x0','x1'],[1,1,1,2,2,2,3,3,4,4,5,6],[1,0,3,3,1,0,1,3,0,1,3,1],[[0,1],[1,2],[0,-1],[1,0],[1,-1],[1,1],[0,0],[0,1],[1,0],[1,2],[0,0],[0,-1]],3);
