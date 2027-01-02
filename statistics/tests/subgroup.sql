CREATE TEMP TABLE sample AS SELECT list(if(i%19=0,NULL,g) ORDER BY i) AS grp,
 list(if(i%23=0,NULL,x) ORDER BY i) AS exposure,list([if(i%31=0,NULL,z)] ORDER BY i) AS adj,
 list((((i*47+i*i)%103)<48+z*3+x*(g-2)*26)::INT ORDER BY i) AS response,
 list(1+(i*13)%29+floor((x+1)*(g-1)*3) ORDER BY i) AS followup,list((i%4<>0)::INT ORDER BY i) AS outcome
 FROM (SELECT i,(i*37)%11/5-1 AS x,i%7-3 AS z,i%3+1 AS g FROM range(1,481) r(i));
CREATE TEMP TABLE forest AS FROM ml_stat_subgroup_forest('logit','arm',['2','1','3'],(SELECT grp FROM sample),(SELECT exposure FROM sample),(SELECT response FROM sample),[],(SELECT adj FROM sample))
 UNION ALL FROM ml_stat_subgroup_forest('efron','arm',['2','1','3'],(SELECT grp FROM sample),(SELECT exposure FROM sample),(SELECT outcome FROM sample),(SELECT followup FROM sample),(SELECT adj FROM sample))
 UNION ALL FROM ml_stat_subgroup_forest('breslow','arm',['2','1','3'],(SELECT grp FROM sample),(SELECT exposure FROM sample),(SELECT outcome FROM sample),(SELECT followup FROM sample),(SELECT adj FROM sample));
SELECT IF(count(*)=12 AND countif(status='ok' AND interaction_status='ok' AND interaction_df=2
 AND excluded=59 AND row_id=j AND category IS NOT DISTINCT FROM ['2','1','3'][j]
 AND n=nn AND events=ee AND abs(ratio-r)<1e-7 AND abs(lower95-lo)<1e-7 AND abs(upper95-hi)<1e-7
 AND abs(p-p0)<1e-7 AND abs(interaction_p/ip-1)<1e-7 AND abs(interaction_chisq-lr)<1e-7)=12,
 'Forest OK',error('forest mismatch')) FROM forest FULL JOIN (VALUES
 ('logit',0,421,176,1.01174321102255,0.742104169237823,1.37935396064616,0.941147520713077,44.6233647534661,2.04248775617927e-10),
 ('logit',1,139,50,1.07244991100802,0.59626601008496,1.92891895926994,0.81534247302072,44.6233647534661,2.04248775617927e-10),
 ('logit',2,141,64,0.24920143906192,0.134301752306822,0.462401689954547,1.05540870158753e-05,44.6233647534661,2.04248775617927e-10),
 ('logit',3,141,62,3.7154250177509,2.05071442775949,6.7314994597328,1.50139060377012e-05,44.6233647534661,2.04248775617927e-10),
 ('efron',0,421,315,0.657627225416656,0.547144799701704,0.790418857759386,7.96019130832323e-06,12.6876257133658,0.00175758801357965),
 ('efron',1,139,104,0.645800694425025,0.46453648960267,0.897794998357535,0.00928531658010098,12.6876257133658,0.00175758801357965),
 ('efron',2,141,105,0.977630866169439,0.723848752526461,1.32038924865353,0.882712654065124,12.6876257133658,0.00175758801357965),
 ('efron',3,141,106,0.463591377714174,0.331601202677851,0.648118775671984,6.90022918654187e-06,12.6876257133658,0.00175758801357965),
 ('breslow',0,421,315,0.672568661356192,0.559940226858541,0.807851592975009,2.21683201438852e-05,11.3089527158018,0.00350180629999313),
 ('breslow',1,139,104,0.655309277872528,0.471718295967912,0.910353177598659,0.0117368036171811,11.3089527158018,0.00350180629999313),
 ('breslow',2,141,105,0.986191707941617,0.730602761940666,1.33119409818463,0.927614208481047,11.3089527158018,0.00350180629999313),
 ('breslow',3,141,106,0.481702199357895,0.345122517771267,0.672332278880794,1.75764706462872e-05,11.3089527158018,0.00350180629999313)) ref(m,j,nn,ee,r,lo,hi,p0,lr,ip) ON method=m AND row_id=j;
SELECT IF(list(status ORDER BY row_id)=['ok','ok','constant_exposure','no_outcome_variation','empty']
 AND count(ratio)=2 AND count(interaction_p)=0 AND countif(interaction_status='empty_level')=5,
 'Sparse OK',error('sparse mismatch')) FROM ml_stat_subgroup_forest('logit','arm',['a','b','c','d'],['a','a','a','a','b','b','c','c'],[0,0,1,1,1,1,0,1],[0,1,0,1,0,1,0,0]);
SELECT IF(list(status ORDER BY row_id)=['ok','ok','fit_failed'] AND count(ratio)=2 AND count(interaction_p)=0
 AND countif(interaction_status='fit_failed')=3,'Separation OK',error('isolation mismatch')) FROM ml_stat_subgroup_forest('logit','s',['a','b'],['a','a','a','a','b','b','b','b'],[0,0,1,1,0,0,1,1],[0,1,0,1,0,0,1,1]);
SELECT IF(count(*)=4 AND countif(n=436 AND row_id=0)=1 AND countif(abs(interaction_p/1.49947515696769e-10-1)<1e-7)=4,
 'Unadjusted OK',error('cohort mismatch')) FROM ml_stat_subgroup_forest('logit','arm',['2','1','3'],(SELECT grp FROM sample),(SELECT exposure FROM sample),(SELECT response FROM sample),[]);
-- lm(y ~ x * arm), partial F against lm(y ~ x + arm)
SELECT IF(count(*)=3 AND countif(status='ok' AND measure='Beta' AND events IS NULL AND ratio IS NULL
 AND interaction_df=1 AND interaction_df2=4 AND interaction_chisq IS NULL
 AND abs(interaction_f-10.59322033898303)<1e-10 AND abs(interaction_p-.0312360411112283)<1e-10)=3
 AND countif(row_id=1 AND abs(beta+1.1)<1e-10 AND abs(lower95+3.3357239405753)<1e-9 AND abs(p-.1684781593797)<1e-10)=1,
 'Gaussian OK',error('Gaussian mismatch')) FROM ml_stat_subgroup_forest('gaussian','arm',['A','B'],['A','A','A','A','B','B','B','B'],[1,2,3,4,1,2,3,4],[4,2,3,0,-2,1,0,3]);
SELECT IF(ml_stat_trend_scores(['b',NULL,'a'],['a','b'])=[2,NULL,1]
 AND ml_stat_trend_scores(['b',NULL,'a'],['a','b'],[0,4])=[4,NULL,0], 'Scores OK',error('scores'));
SELECT IF(countif(status='empty' AND n=0)=1 AND countif(excluded=1 AND interaction_status='empty_level')=3,
 'Missing OK',error('missing')) FROM ml_stat_subgroup_forest('gaussian','g',['a','b'],['a','a','a','b'],[1,2,3,NULL],[1,4,3,2]);
CREATE TEMP TABLE count_forest AS SELECT s.* FROM (VALUES ('poisson'),('quasipoisson')) m(family),
 LATERAL ml_stat_subgroup_forest(m.family,'arm',['A','B'],['A','A','A','A','A','A','B','B','B','B','B','B'],[0,0,0,1,1,1,0,0,0,1,1,1],[1,2,3,3,4,8,6,7,5,2,4,3]) s;
SELECT IF(count(*)=6 AND countif(status='ok' AND measure='MR' AND interaction_status='ok')=6
 AND countif(row_id=1 AND events=21 AND n=6 AND abs(ratio-2.5)<1e-9
 AND IF(method='poisson',abs(p-.057840869591358)<1e-8 AND abs(interaction_chisq-7.043041525254)<1e-8
 AND abs(interaction_p-.00795737864086)<1e-9 AND interaction_f IS NULL,
 abs(p-.123497537746569)<1e-8 AND interaction_df2=8 AND abs(interaction_f-11.73840254192)<1e-8
 AND abs(interaction_p-.00900603858583)<1e-9 AND interaction_chisq IS NULL))=2,
 'Counts OK',error('count fit')) FROM count_forest;
