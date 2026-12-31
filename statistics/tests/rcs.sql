CREATE TEMP TABLE sample AS SELECT list(if(i%19=0,NULL,x) ORDER BY i) AS xs,
 list(3+x+x*x/5+((i*17)%23)/10 ORDER BY i) AS ys
 FROM (SELECT i,(i-61)/10 AS x FROM range(1,122) r(i));
CREATE TEMP TABLE basis AS FROM ml_stat_rcs_basis('dose',[-4,-1.5,0,2,4.5],(SELECT xs FROM sample));
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_ols((SELECT names FROM basis),(SELECT levels FROM basis),
 (SELECT features FROM basis),(SELECT ys FROM sample));
SELECT IF(row_ids=list_filter(range(1,122),lambda j:j%19<>0)
 AND excluded_ids=[19,38,57,76,95,114] AND len(model.beta)=4
 AND abs(model.intercept-.8783282274739547)<1e-9
 AND list_distance(model.beta,[-.6851220046403134,4.5434358387817593,-13.35955308325688,14.67119201683815])<1e-8,
 'Spline fit OK',error('spline fit mismatch')) FROM fitted;
SELECT IF(features[:5]=[[-1,0],[0,0],[1,.25],[2,1.5],[3,3]] AND features[6]=[NULL,NULL]
 AND abs(features[7][2]-(1.5e12-1.5))<.001,'Tails OK',error('basis mismatch'))
 FROM ml_stat_rcs_basis('z',[0,1,2],[-1,0,1,2,3,NULL,1000000000000]);
