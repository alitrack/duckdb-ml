#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli() { "${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' "$@"; }
out=$(mktemp -d)
trap 'rm -f "$out/model.parquet"; rmdir "$out"' EXIT
cli <<SQL
CREATE TEMP TABLE sample AS SELECT list([sin(i*.7)+i%5,cos(i*.31)+i%7] ORDER BY i) AS obs FROM range(80) t(i);
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_var(['a','b'],(SELECT obs FROM sample),2);
-- R lm on the two response columns of embed(obs,3), with intercept.
SELECT IF(n_used=78 AND model.series=['a','b'] AND model.lag_order=2 AND len(reports)=2
 AND abs(model.weights[1][4]+0.402071241192325)<1e-11
 AND abs((reports[1]->>'\$.coefficients[3].std_error')::DOUBLE-0.106119461779828)<1e-11
 AND abs((reports[1]->>'\$.coefficients[3].p_value')::DOUBLE-0.000308632747997032)<1e-11,
 'VAR fit OK',error('VAR fit')) FROM fitted;
COPY (SELECT model FROM fitted) TO '$out/model.parquet' (FORMAT parquet);
SQL
plain() { "${DUCKDB_BIN:-duckdb}" -bail -init /dev/null -list -noheader \
 -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet; LOAD json' \
 -cmd '.read core.sql' -cmd "CREATE TEMP TABLE f AS FROM '$out/model.parquet'" "$@"; }
plain <<'SQL'
SELECT IF(count(*)=3 AND max(horizon)=3 AND countif(series=['a','b'])=3
 AND abs(max(prediction[1]) FILTER(horizon=1)-2.295654553568043)<1e-11
 AND abs(max(prediction[2]) FILTER(horizon=3)-2.994145622639686)<1e-11
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'VAR replay OK',error('VAR replay')) FROM ml_stat_forecast_var((SELECT model FROM f),3);
SQL
for args in "['a','a'],[[1,2],[2,1],[2,2],[1,3],[2,4]],1" "['a','b'],[[1,2],[2,1],[2],[1,3],[2,4]],1" \
 "['a','b'],[[1,2],[2,1],[2,NULL],[1,3],[2,4]],1" "['a','b'],[[1,2],[2,1],[2,2],[1,3],[2,4]],0.5"; do
 if msg=$(cli -c "FROM ml_stat_fit_var($args)" 2>&1); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'fit_var: expected' >/dev/null
done
for args in '(SELECT model FROM f),0' '(SELECT model FROM f),1.5' '(SELECT model FROM f),10001' \
 '(SELECT struct_update(model,history:=[1.0,2.0]) FROM f),2'; do
 if msg=$(plain -c "FROM ml_stat_forecast_var($args)" 2>&1); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'forecast_var: invalid' >/dev/null
done
