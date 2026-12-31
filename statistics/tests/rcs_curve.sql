CREATE TEMP TABLE cohort0 AS SELECT list(if(i%23=0,NULL,x) ORDER BY i) AS dose,
 list([if(i%31=0,NULL,z)] ORDER BY i) AS adj,
 list((((i*37+i*i)%101)<35+4*z+.75*x*x)::INT ORDER BY i) AS response,
 list(1+(i*7)%29+floor(abs(x)*2) ORDER BY i) AS followup,list((i%4<>0)::INT ORDER BY i) AS status
 FROM (SELECT i,(i*71)%361/20-9 AS x,i%7-3 AS z FROM range(1,361) r(i));
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_rcs('logit',(SELECT dose FROM cohort0),(SELECT response FROM cohort0),[],(SELECT adj FROM cohort0)) UNION ALL FROM ml_stat_fit_rcs('efron',(SELECT dose FROM cohort0),(SELECT status FROM cohort0),(SELECT followup FROM cohort0),(SELECT adj FROM cohort0)) UNION ALL FROM ml_stat_fit_rcs('breslow',(SELECT dose FROM cohort0),(SELECT status FROM cohort0),(SELECT followup FROM cohort0),(SELECT adj FROM cohort0));
SELECT IF(count(*)=3 AND countif(row_ids=list_filter(range(1,361),lambda i:i%23<>0 AND i%31<>0)
 AND list_distance(knots,[-8.0675,-3.97125,.025,4.12125,8.1175])<1e-10
 AND overall.df=4 AND nonlinear.df=3 AND abs(overall.chisq-a)<1e-8 AND abs(nonlinear.chisq-b)<1e-8
 AND abs(overall.p/c-1)<1e-7 AND abs(nonlinear.p/d-1)<1e-7)=3,'LR OK',error('LR mismatch'))
 FROM fitted FULL JOIN (VALUES
 ('logit',32.40518903372043,32.32425192581383,1.580871468855862e-06,4.471398671707839e-07),
 ('efron',81.28912036724478,81.25234907087861,9.286457438933566e-17,1.653424096441665e-17),
 ('breslow',76.66421557041167,76.61763536045601,8.857768583404028e-16,1.630638244086014e-16)) gold(meth,a,b,c,d) ON model.method=meth;
SELECT IF(list_distance(knots,[1,8.35,65.5,122.65,130])<1e-9,'Ties OK',error('ties mismatch'))
 FROM ml_stat_rcs_knots(repeat([0],15)||range(1,131)||repeat([131],15));
SELECT IF(knots=[5,24,43],'Small OK',error('small mismatch')) FROM ml_stat_rcs_knots(range(1,48),3);
SELECT IF(knots=[-4,0,4] AND overall.df=2 AND nonlinear.df=1,'Fixed OK',error('fixed mismatch'))
 FROM ml_stat_fit_rcs('logit',(SELECT dose FROM cohort0),(SELECT response FROM cohort0),[],[],5,[-4,0,4]);
