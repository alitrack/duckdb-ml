-- R survival::coxph, complete cases, nested partial likelihood ratio.
CREATE TEMP TABLE cases0 AS WITH d AS (
 SELECT i,1+i*7%13 AS t,(i%5<>0)::INT AS e,IF(i%23=0,NULL,(1+i%4)::VARCHAR) AS g,
 IF(i%19=0,NULL,i%7-3) AS a,i%3 AS b FROM range(1,121) r(i)
) SELECT list(g ORDER BY i) AS gs,list(t ORDER BY i) AS ts,list(e ORDER BY i) AS es,
 list([a,b] ORDER BY i) AS xs FROM d;
CREATE TEMP TABLE adjusted AS FROM ml_stat_cox_factor('stage',(select gs from cases0),['1','2','3','4'],'1',(select ts from cases0),(select es from cases0),(select xs from cases0),ties:='efron');
WITH expected(id,size0,ev,h,lo,hi,p0) AS (VALUES
 (1,28,22,1,NULL,NULL,NULL),
 (2,28,22,.85439724838085562,.46876092449027312,1.5572856437096751,.60741260194185653),
 (3,27,21,.91287873716844359,.49530839841621599,1.6824822503291703,.77013691741008783),
 (4,26,22,.88976207127726037,.48992237340638212,1.6159224123184073,.70123858528431082))
SELECT IF(count(*)=4 AND countif(n=109 AND excluded=11 AND level_n=size0 AND level_events=ev
 AND variable_name='stage' AND category=id::VARCHAR AND reference_level='1' AND is_reference=(id=1)
 AND abs(hr-h)<1e-9 AND IF(id=1,coalesce(lower95,upper95,p) IS NULL,
 abs(lower95-lo)<1e-9 AND abs(upper95-hi)<1e-9 AND abs(p-p0)<1e-9)
 AND ties_method='efron' AND lr_df=3 AND abs(lr_chisq-.28111635869709062)<1e-9
 AND abs(overall_p-.96353995747712717)<1e-9)=4,'Adjusted factor OK',error('adjusted mismatch'))
FROM adjusted FULL JOIN expected ON id=level_id;
SELECT IF(count(*)=4 AND countif(n=115 AND excluded=5 AND lr_df=3 AND ties_method='breslow'
 AND abs(overall_p-.97329183079378168)<1e-9)=4 AND countif(is_reference AND level_id=3 AND hr=1)=1
 AND countif(level_id=2 AND abs(hr-.87144633091312973)<1e-9)=1,
 'Unadjusted factor OK',error('unadjusted mismatch')) FROM ml_stat_cox_factor('stage',(select gs from cases0),['1','2','3','4'],'3',(select ts from cases0),(select es from cases0));
SELECT IF(count(*)=4 AND countif(abs(a.overall_p-b.overall_p)<1e-9
 AND abs(a.hr/b.hr-(SELECT hr FROM adjusted WHERE level_id=4))<1e-9)=4,
 'Reference change OK',error('reference mismatch')) FROM adjusted a JOIN ml_stat_cox_factor('stage',(select gs from cases0),['1','2','3','4'],'4',(select ts from cases0),(select es from cases0),(select xs from cases0),ties:='efron') b USING(level_id);
