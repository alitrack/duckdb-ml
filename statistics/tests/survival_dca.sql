SELECT IF(count(*)=3 AND countif(threshold=0 AND abs(model-.625)<1e-12 AND model=treat_all)=1
 AND countif(threshold=.5 AND selected=3 AND abs(model-.75)<1e-12 AND abs(treat_all-.25)<1e-12)=1
 AND countif(threshold=.9 AND selected=0 AND model=0 AND treat_none=0)=1,'AJ DCA OK',error('AJ DCA mismatch')) FROM ml_stat_survival_dca([1,2,3,4],[1,0,1,0],[.8,.7,.5,.1],3,[0,.5,.9]);
SELECT IF(count(*)=1 AND countif(abs(model)<1e-12 AND abs(treat_all+.5)<1e-12 AND selected=2)=1,'Competition OK',error('competition mismatch')) FROM ml_stat_survival_dca([1,3,4,5],[1,3,0,3],[.6,.5,.4,.1],3,[.5],3);
SELECT IF(count(*)=3 AND countif(threshold=.5 AND n=3 AND excluded_n=1 AND abs(model-2./3)<1e-12 AND abs(treat_all-1./3)<1e-12)=1,'Complete DCA OK',error('complete mismatch')) FROM ml_stat_survival_dca([1,2,3,4],[1,0,1,0],[.8,.7,.5,.1],3,[0,.5,.9],1,'complete_case');
SELECT IF(count(*)=1 AND countif(model IS NULL AND treat_all=-1 AND selected=1)=1,'Unsupported OK',error('unsupported mismatch')) FROM ml_stat_survival_dca([1,3],[0,0],[.6,.1],2,[.5]);
-- Threshold censoring and score ties. No censoring in the binary reference below.
SELECT IF(count(*)=1 AND countif(n=2 AND excluded_n=1 AND selected=1 AND model=.5)=1,
 'Horizon DCA OK',error('horizon mismatch')) FROM ml_stat_survival_dca([2,2,3],[0,1,0],[.9,.5,.2],2,[.5],1,'complete_case');
SELECT IF(count(*)=3 AND countif(abs(model-CASE threshold WHEN .1 THEN 4./9 WHEN .3 THEN 5./14 ELSE 1./6 END)<1e-12)=3,
 'Binary DCA OK',error('binary mismatch')) FROM ml_stat_survival_dca([2,1,2,1,2,1],[0,1,0,1,0,1],[.1,.3,.3,.5,.8,.9],1,[.1,.3,.5]);
