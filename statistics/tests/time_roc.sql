-- timeROC marginal, target 1. The event at 3 is excluded at 3 and included at 3.5.
WITH expected(k,y,x1,x2) AS (VALUES (5,0,0,0),(4,4./9,0.5,1./3),(3,4./9,0.5,1./3),
 (2,1,1,2./3),(1,1,1,1)), actual AS (
 SELECT coalesce(cutoff,5) AS k,* FROM ml_stat_time_roc([1,1,2,3,4,5],[1,0,2,1,0,1],[4,3,1,2,2,4],3.5))
SELECT CASE WHEN count(*)=5 AND countif(abs(y-tp)<1e-12 AND abs(x1-fp_1)<1e-12 AND abs(x2-fp_2)<1e-12
 AND abs(auc_1-0.47222222222222221)<1e-12 AND abs(auc_2-0.64814814814814814)<1e-12)=5
 THEN 'ROC points OK' ELSE error('ROC mismatch') END FROM expected FULL JOIN actual USING(k);
SELECT CASE WHEN auc_1=0.75 AND abs(auc_2-5./6)<1e-12 THEN 'Strict ROC OK' ELSE error('ROC boundary') END
FROM ml_stat_time_roc([1,1,2,3,4,5],[1,0,2,1,0,1],[4,3,1,2,2,4],3) WHERE cutoff IS NULL;
SELECT CASE WHEN n=6 AND abs(censor_survival-0.8)<1e-12 AND abs(brier-0.25666666666666671)<1e-12
 THEN 'Brier OK' ELSE error('Brier mismatch') END FROM ml_stat_time_brier([1,1,2,3,4,5],[1,0,2,1,0,1],[.8,.6,.2,.4,.4,.8],3);
SELECT CASE WHEN auc_1=0.5 AND auc_2=0.5 THEN 'Tied marker OK' ELSE error('ties') END
FROM ml_stat_time_roc([1,2,3],[9,0,9],[4,4,4],1.5,9) WHERE cutoff IS NULL;
SELECT CASE WHEN auc_1 IS NULL AND auc_2=1 THEN 'No survivor OK' ELSE error('controls') END
FROM ml_stat_time_roc([1,2,3],[9,3,0],[4,2,1],3,9) WHERE cutoff IS NULL;
SELECT CASE WHEN auc_1 IS NULL AND auc_2 IS NULL AND tp IS NULL THEN 'No cases OK' ELSE error('cases') END
FROM ml_stat_time_roc([1,2],[0,1],[1,2],0) WHERE cutoff IS NULL;
SELECT CASE WHEN censor_survival=0 AND brier IS NULL THEN 'No support OK' ELSE error('support') END
FROM ml_stat_time_brier([1,2],[1,0],[0.5,0.2],2);
