-- Gaussian pointwise prediction intervals conditional on the fitted state.
CREATE OR REPLACE TEMP MACRO ml_stat_forecast_ses(model0,horizon0) AS TABLE
WITH args AS MATERIALIZED (SELECT model0 AS v,horizon0 AS h), checked AS MATERIALIZED (
 SELECT v.level::DOUBLE AS pred, v.alpha::DOUBLE AS a, sqrt(v.sigma2::DOUBLE) AS sigma,
 CASE WHEN v.kind='ses-additive-v1' AND isfinite(v.level) AND isfinite(v.sigma2)
 AND v.sigma2>=0 AND v.alpha BETWEEN 0 AND 1 AND h BETWEEN 1 AND 10000 AND h=trunc(h)
 THEN h::BIGINT ELSE error('SES: invalid model or integer horizon outside 1..10000') END AS n
 FROM args
), steps AS (
 SELECT unnest(range(1,n+1)) AS horizon,pred AS prediction,sigma,a FROM checked
)
SELECT horizon,prediction,sigma*sqrt(1+(horizon-1)*a*a) AS std_error,
 prediction-1.2815515655446004*std_error AS lower80, prediction+1.2815515655446004*std_error AS upper80,
 prediction-1.959963984540054*std_error AS lower95, prediction+1.959963984540054*std_error AS upper95
FROM steps ORDER BY horizon;
