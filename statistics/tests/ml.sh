#!/bin/sh
set -eu
# Supported engines are 1.5.6 and 2.x (nothing older); override with DUCKDB=/path/to/duckdb.
if [ -n "${DUCKDB:-}" ]; then :
elif command -v duckdb >/dev/null && duckdb --version 2>&1 | grep -q '^v2\.'; then DUCKDB=$(command -v duckdb)
elif command -v duckdb >/dev/null && duckdb --version 2>&1 | grep -q '^v1\.5\.'; then DUCKDB=$(command -v duckdb)
elif command -v duckdb >/dev/null; then echo "error: $(duckdb --version 2>&1 | head -1) is not supported; ml-statistics tests require DuckDB 1.5.6 or 2.x (set DUCKDB=/path/to/duckdb)" >&2; exit 2
else echo "error: no duckdb on PATH; set DUCKDB=/path/to/duckdb (1.5.6 or 2.x)" >&2; exit 2; fi
command -v "$DUCKDB" >/dev/null
echo "engine: $DUCKDB ($($DUCKDB --version 2>&1 | head -1))"
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
mkdir -p artifacts
out=$(mktemp -d "${TMPDIR:-artifacts}/stat-ml.XXXXXXXX")
cd "$out"
run_ml() {
  $DUCKDB -unsigned -bail -list -init /dev/null -cmd "LOAD '$ML_EXTENSION'" -c "$1"
}
run_ml "CREATE TEMP TABLE fit AS SELECT ml_fit_summary('linear_regression',
  json_object('columns',['x'],'rows',[[1],[2],[3],[4],[5]],'target',[2,5,7,9,10])::VARCHAR)::JSON AS r;
COPY (SELECT r->'artifact' AS model FROM fit) TO 'model.parquet' (FORMAT PARQUET);
COPY (SELECT r->'report' AS report FROM fit) TO 'report.json' (FORMAT JSON);"
run_ml "WITH scores AS (SELECT ml_predict_mixed(model::VARCHAR,
  json_object('columns',['x'],'rows',[[6],[7]])::VARCHAR)::JSON AS r FROM 'model.parquet')
SELECT CASE WHEN count(*)=1 AND bool_and(coalesce(json_array_length(r,'/predictions')=2
 AND abs((r->>'/predictions/0')::DOUBLE-12.6)<1e-10
 AND abs((r->>'/predictions/1')::DOUBLE-14.6)<1e-10,false))
 THEN 'ML reload OK' ELSE error('prediction mismatch') END AS result FROM scores;"
# Synthetic component checks. These do not consume R model objects.
run_ml "WITH fit AS (SELECT ml_logit_summary(
  json_object('columns',['x'],'rows',[[0],[0],[0],[0],[1],[1],[1],[1]],
  'target',[0,0,0,1,0,1,1,1])::VARCHAR)::JSON AS r)
SELECT CASE WHEN abs((r->>'/coefficients/1/estimate')::DOUBLE-ln(9))<1e-8
 THEN 'Logit OK' ELSE error('log odds mismatch') END FROM fit;"
run_ml "SELECT ml_cox_train('cox','[1,2,3,4,5,6]','[1,1,1,1,1,1]',
 '[[1],[0],[1],[0],[0],[1]]','{}');
WITH pred AS (SELECT ml_predict_batch_value('cox','[[0],[1]]')::JSON AS r)
SELECT CASE WHEN json_array_length(r)=2 AND abs((r->>0)::DOUBLE-1)<1e-9
 AND (r->>1)::DOUBLE>0 AND (r->>1)::DOUBLE<1 THEN 'Cox risk OK' ELSE error('risk mismatch') END FROM pred;"
run_ml "SELECT ml_km_train('km','[1,2,3,4]','[1,1,1,1]');
SELECT CASE WHEN (ml_predict_batch_value('km','[[0]]')::JSON->>0)::DOUBLE=2
 THEN 'KM first crossing OK' ELSE error('KM behavior changed') END;"
