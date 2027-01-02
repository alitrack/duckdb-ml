#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli() { "${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' "$@"; }
cli <<'SQL'
CREATE TEMP TABLE sample AS SELECT list([sin(i*.7)+i%5,cos(i*.31)+i%7] ORDER BY i) AS obs FROM range(80) t(i);
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_var_interval(['a','b'],(SELECT obs FROM sample),2);
CREATE TEMP TABLE bands AS FROM ml_stat_forecast_var_interval((SELECT interval_model FROM fitted),3,0.95);
SELECT IF(count(*)=3 AND countif(p.prediction=b.prediction)=3
 AND abs(max(b.std_error[1]) FILTER(b.horizon=1)-1.46468121725496)<1e-10
 AND abs(max(b.lower_bound[2]) FILTER(b.horizon=2)+0.909435427989604)<1e-10
 AND abs(max(b.upper_bound[1]) FILTER(b.horizon=3)-4.93716110695179)<1e-10,
 'VAR intervals OK',error('VAR intervals mismatch')) FROM bands b JOIN
 ml_stat_forecast_var((SELECT interval_model.model FROM fitted),3) p USING(horizon);
SQL
for args in '0,0.95' '2.5,0.95' '10001,0.95' '1,0' '1,1'; do
 if msg=$(cli <<SQL 2>&1
CREATE TEMP TABLE sample AS SELECT list([sin(i*.7)+i%5,cos(i*.31)+i%7] ORDER BY i) AS obs FROM range(80) t(i);
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_var_interval(['a','b'],(SELECT obs FROM sample),2);
FROM ml_stat_forecast_var_interval((SELECT interval_model FROM fitted),$args);
SQL
 ); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'VAR intervals:' >/dev/null
done
