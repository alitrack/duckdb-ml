-- Load the candidate ml extension first, then run with DuckDB CLI -bail.
SELECT ml_train_model('axes', 'pca', '[]',
    '[[2,0],[-2,0],[0,1],[0,-1]]', '{"k":2}');
WITH projections AS (
    SELECT id, ml_pca_output('axes', x)::JSON AS j
    FROM (VALUES (1, '[[2,0]]'), (2, '[[0,1]]')) t(id, x)
)
SELECT IF(count(*) = 2 AND count(*) FILTER (WHERE
    abs((j->>'$.explained_variance_ratio[0]')::DOUBLE - 0.8) < 1e-12 AND
    abs((j->>'$.explained_variance_ratio[1]')::DOUBLE - 0.2) < 1e-12 AND
    abs(abs((j->>'$.loadings[1][1]')::DOUBLE) - 1) < 1e-12 AND
    abs(abs((j->>'$.scores[0][0]')::DOUBLE) - IF(id=1,2,0)) < 1e-12 AND
    abs(abs((j->>'$.scores[0][1]')::DOUBLE) - IF(id=1,0,1)) < 1e-12
) = 2, 'ok', error('incorrect PCA projection')) FROM projections;
SELECT ml_train_model('one_axis', 'pca', '[]', '[[1,-1],[-1,1]]', '{"n_components":1}');
SELECT IF(json_array_length(ml_pca_output('one_axis','[]'), '$.loadings') = 1,
          'ok', error('incorrect PCA component count'));
