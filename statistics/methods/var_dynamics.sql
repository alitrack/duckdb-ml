-- One row per response and impulse, with the original model ordering.
CREATE OR REPLACE TEMP MACRO ml_stat_var_dynamics(saved0,horizon0) AS TABLE
WITH inputs0 AS MATERIALIZED (
 SELECT saved0 AS bundle,CASE WHEN horizon0 BETWEEN 1 AND 10000 AND horizon0=trunc(horizon0)
 THEN horizon0::BIGINT ELSE error('VAR dynamics: expected integer horizon 1..10000') END AS steps
), solved0 AS MATERIALIZED (
 SELECT bundle.model.series AS labels,ml_var_dynamics(json_object('model',bundle.model,
 'covariance',bundle.covariance,'horizon',steps)::VARCHAR)::JSON::DOUBLE[][] AS cells FROM inputs0
), expanded0 AS (
 SELECT labels,len(labels) AS m,generate_subscripts(cells,1)-1 AS idx,unnest(cells) AS cell FROM solved0
)
SELECT idx//(m*m) AS irf_lag,idx//(m*m)+1 AS fevd_horizon,
 labels[(idx//m)%m+1] AS response,labels[idx%m+1] AS impulse,
 cell[1] AS irf,cell[2] AS orthogonal_irf,cell[3] AS fevd
FROM expanded0 ORDER BY idx;
