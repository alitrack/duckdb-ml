-- survival::coxph and cox.zph with exact ties, including a same-time censor.
CREATE TEMP TABLE efron_case AS SELECT '{"time":[1,1,1,2,2,3,3,4,4,5,5,6],"event":[1,1,0,1,1,1,0,1,1,1,0,1],"x":[[0],[1],[0],[1],[1],[0],[1],[0],[0],[1],[0],[0]],"ties":"efron"}' AS arg;
WITH reports AS (SELECT ml_cox_summary(arg)::JSON fit,ml_cox_zph(arg)::JSON ph,
 ml_cox_summary(replace(arg,'efron','breslow'))::JSON br FROM efron_case)
SELECT IF((fit->>'ties')='efron' AND (ph->'report')=fit
 AND abs((fit->>'$.terms[0].beta')::DOUBLE-0.6892614807100443)<1e-8
 AND abs((fit->>'$.terms[0].se')::DOUBLE-0.7199093829461758)<1e-8
 AND abs((fit->>'loglik')::DOUBLE+14.74901102976935)<1e-9
 AND abs((ph->>'$.global.chisq')::DOUBLE-0.0005153210685267053)<1e-8
 AND abs((ph->>'$.residuals[0].scaled[0]')::DOUBLE+2.03241343737055)<1e-8
 AND abs((br->>'$.terms[0].beta')::DOUBLE-0.6834849301002341)<1e-8,
 'Cox ties OK',error('Cox ties mismatch')) FROM reports;
select ml_cox_train('ef_fit','[1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6]','[1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1]','[[0], [1], [0], [1], [1], [0], [1], [0], [0], [1], [0], [0]]','{"ties":"efron","lr":0.5,"max_epochs":3000}');
SELECT IF(abs(ln((ml_predict_batch_value('ef_fit','[[1]]')::JSON->>0)::DOUBLE)-0.6892614807100443)<1e-5,
 'Efron training OK',error('Efron training mismatch'));
