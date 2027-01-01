CREATE TEMP TABLE criteria_reports AS
SELECT 'ols' AS family, report FROM ml_stat_fit_ols(['x'],[[]],[[1],[2],[3],[4],[5]],[2,5,5,8,11])
UNION ALL SELECT 'logit',report FROM ml_stat_fit_logit(['x'],[[]],[[0],[0],[0],[1],[1],[1]],[1,0,0,0,1,1])
UNION ALL SELECT 'cox',report FROM ml_stat_fit_cox(['x'],[1,1,1,1,3,3],[1,1,1,0,0,0],[[1],[1],[0],[0],[1],[0]],'breslow')
UNION ALL SELECT 'cox',report FROM ml_stat_fit_cox(['x'],[1,1,1,1,3,3],[1,1,1,0,0,0],[[1],[1],[0],[0],[1],[0]],'efron');
-- Reference from RSS=2.7, group proportions 1/3 and 2/3, and a tied risk set.
-- At t=1, risk weight = 3*(1+HR), death weight = 1+2*HR.
WITH fits AS MATERIALIZED (
 SELECT family,report,ml_stat_criteria(report) AS s,(report->>'$.terms[0].hr')::DOUBLE AS hr
 FROM criteria_reports
), expected AS (
 SELECT *,CASE WHEN family='ols' THEN -2.5*(1+ln(2*pi()*2.7/5))
 WHEN family='logit' THEN 2*ln(1.0/3)+4*ln(2.0/3)
 WHEN s.ties='breslow' THEN 2*ln(2)-3*ln(9)
 ELSE 2*ln(hr)-ln(3*(1+hr))-ln(3*(1+hr)-(1+2*hr)/3)-ln(3*(1+hr)-2*(1+2*hr)/3) END AS ll,
 CASE family WHEN 'ols' THEN 3 WHEN 'logit' THEN 2 ELSE 1 END AS k,
 CASE family WHEN 'ols' THEN 5 WHEN 'logit' THEN 6 ELSE 3 END AS m FROM fits
)
SELECT IF(count(*)=4 AND count(DISTINCT s.ties)=2 AND countif(
 s.family=family AND s.n=IF(family='ols',5,6) AND s.parameters=k AND s.bic_n=m
 AND s.ties IS NOT DISTINCT FROM (report->>'ties') AND abs(s.log_likelihood-ll)<1e-10
 AND abs(s.aic-(2*k-2*ll))<1e-10 AND abs(s.bic-(ln(m)*k-2*ll))<1e-10)=4,
 'Criteria OK',error('information criteria mismatch')) FROM expected;
