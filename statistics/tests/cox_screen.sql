-- R survival 3.5-8, coxph(Surv(t,e) ~ v, ties="breslow") per column.
CREATE TEMP TABLE screen AS FROM ml_stat_cox_screen(['a','flat','empty','b','censored'],[1, 5, 15, 11, 12, 4, 1, 3, 6, 14, 14, 2, 3, 8, 5, 10, 5, 5, 11, 2, 6, 10, 14, 12, 8, 7, 9, 3, 11, 9, 3, 8, 14, 10, 13, 13, 5, 2, 9, 14, 11, 15, 9, 15, 2, 11, 13, 4, 10, 1, 3, 13, 14, 1, 4, 5, 3, 10, 15, 13],[0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0],[[2, 1, NULL, NULL, 1], [-2, 1, NULL, 1, 1], [2, 1, NULL, 0, 0], [2, 1, NULL, NULL, 0], [1, 1, NULL, 0, NULL], [0, 1, NULL, 0, NULL], [-3, 1, NULL, NULL, NULL], [-2, 1, NULL, 1, 1], [-2, 1, NULL, 1, NULL], [-1, 1, NULL, 1, 1], [3, 1, NULL, 0, 0], [-3, 1, NULL, 0, NULL], [1, 1, NULL, 1, NULL], [-1, 1, NULL, 1, 1], [-3, 1, NULL, 0, 0], [1, 1, NULL, 0, 0], [0, 1, NULL, 1, NULL], [3, 1, NULL, 1, 1], [-3, 1, NULL, 1, 1], [1, 1, NULL, 0, 0], [-3, 1, NULL, 0, 0], [0, 1, NULL, 0, 0], [-3, 1, NULL, 1, 1], [2, 1, NULL, 0, NULL], [2, 1, NULL, 1, NULL], [-2, 1, NULL, 0, NULL], [-3, 1, NULL, 0, 0], [-2, 1, NULL, 0, NULL], [2, 1, NULL, 1, 1], [1, 1, NULL, 1, 1], [0, 1, NULL, 0, 0], [0, 1, NULL, 0, 0], [-2, 1, NULL, 1, NULL], [-3, 1, NULL, 1, NULL], [1, 1, NULL, 1, 1], [0, 1, NULL, 0, NULL], [-1, 1, NULL, 1, 1], [-1, 1, NULL, 1, 1], [3, 1, NULL, 0, NULL], [3, 1, NULL, 1, 1], [0, 1, NULL, 0, 0], [-3, 1, NULL, 0, 0], [-1, 1, NULL, 1, 1], [-2, 1, NULL, 1, NULL], [1, 1, NULL, 0, 0], [2, 1, NULL, 1, 1], [3, 1, NULL, 0, 0], [1, 1, NULL, 0, 0], [-3, 1, NULL, 0, 0], [-1, 1, NULL, 1, 1], [-3, 1, NULL, 1, NULL], [0, 1, NULL, 0, NULL], [1, 1, NULL, 0, NULL], [-3, 1, NULL, 1, 1], [-2, 1, NULL, 1, 1], [-3, 1, NULL, 1, 1], [1, 1, NULL, 0, 0], [-1, 1, NULL, 0, NULL], [2, 1, NULL, 0, 0], [-2, 1, NULL, 0, 0]]);
SELECT CASE WHEN count(*)=5 AND count(DISTINCT feature_id)=5
 AND countif(feature_id=1 AND covariate='a' AND status='ok' AND n=60 AND events=20 AND excluded=0
 AND abs(beta+0.1366864214616011)<1e-9 AND abs(se-0.1096638006901937)<1e-9
 AND abs(z+1.2464133159833457)<1e-9 AND abs(hr-0.8722437001566988)<1e-9
 AND abs(lower95-0.703544941863548)<1e-9 AND abs(upper95-1.0813937066306243)<1e-9
 AND abs(p-0.2126126950860661)<1e-9)=1
 AND countif(feature_id=4 AND covariate='b' AND status='ok' AND n=57 AND events=19 AND excluded=3
 AND abs(beta-0.002859784156271689)<1e-9 AND abs(se-0.4681494284849733)<1e-9
 AND abs(z-0.006108699449931043)<1e-9 AND abs(hr-1.0028638772398304)<1e-9
 AND abs(lower95-0.400638307481134)<1e-9 AND abs(upper95-2.510333978285053)<1e-9
 AND abs(p-0.9951259933355757)<1e-9)=1
 AND countif(feature_id=2 AND status='constant')=1
 AND countif(feature_id=3 AND status='all_missing' AND n=0 AND excluded=60)=1
 AND countif(feature_id=5 AND status='no_events' AND n=40 AND events=0)=1
 AND countif(status<>'ok' AND coalesce(beta,se,z,hr,lower95,upper95,p) IS NULL)=3
 THEN 'Univariable reference OK' ELSE error('screen mismatch') END FROM screen;
SELECT CASE WHEN count(*)=3 AND countif(covariate='good' AND status='ok' AND abs(hr-0.5)<1e-9)=1
 AND countif(covariate='separated' AND status='fit_failed' AND hr IS NULL)=1
 AND countif(covariate='bad' AND status='nonfinite' AND hr IS NULL)=1
 THEN 'Isolation OK' ELSE error('isolation mismatch') END FROM ml_stat_cox_screen(['good','separated','bad'],[1,1,2,2,3,3,4,4],[1,1,1,0,1,1,1,0],[[1,8,1],[0,8,2],[0,6,3],[1,6,4],[1,4,5],[0,4,6],[0,2,7],[1,2,'NaN'::double]]);

-- R survival::coxph(ties="efron"). Removing rows 4 and 8 changes the tied risk sets.
CREATE TEMP TABLE ef_screen AS FROM ml_stat_cox_screen(['full','partial','sep','bad','flat','empty','censored'],[1,1,2,2,3,3,4,4],[1,1,1,0,1,1,1,0],
 [[1,0,8,1,1,NULL,NULL],[0,1,8,2,1,NULL,NULL],[0,1,6,3,1,NULL,NULL],[1,NULL,6,4,1,NULL,1],
  [1,0,4,5,1,NULL,NULL],[0,1,4,6,1,NULL,NULL],[0,1,2,7,1,NULL,NULL],[1,NULL,2,'NaN'::DOUBLE,1,NULL,0]],ties:='efron');
SELECT IF(count(*)=7 AND countif(feature_id=1 AND status='ok' AND n=8 AND events=6
 AND excluded=0 AND abs(hr-.5)<1e-9)=1
 AND countif(feature_id=2 AND covariate='partial' AND status='ok' AND n=6 AND events=6 AND excluded=2
 AND abs(beta+.47729905916799931)<1e-9 AND abs(se-.91648842209052417)<1e-9
 AND abs(z+.52079114985356045)<1e-9 AND abs(hr-.62045694820624775)<1e-9
 AND abs(lower95-.10294263797878607)<1e-9 AND abs(upper95-3.7396246311148791)<1e-9
 AND abs(p-.60251226896145271)<1e-9)=1
 AND list(status ORDER BY feature_id)=['ok','ok','fit_failed','nonfinite','constant','all_missing','no_events']
 AND countif(status<>'ok' AND coalesce(beta,se,z,hr,lower95,upper95,p) IS NULL)=5,
 'Efron screen OK',error('Efron screening mismatch')) FROM ef_screen;
