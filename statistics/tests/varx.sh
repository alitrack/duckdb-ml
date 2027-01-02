#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli() { "${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' "$@"; }
out=$(mktemp -d)
trap 'rm -f "$out/model.parquet"; rmdir "$out"' EXIT
cli <<SQL
CREATE TEMP TABLE sample AS SELECT list([sin(i*.7)+i%5,cos(i*.31)+i%7] ORDER BY i) AS obs,
 list([sin(i*.7),cos(i*.31)] ORDER BY i) AS drivers FROM range(80) t(i);
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_varx(['a','b'],(SELECT obs FROM sample),2,
 ['u','v'],(SELECT drivers FROM sample));
SELECT IF(n_used=78 AND model.exogenous=['u','v'] AND model.lag_order=2
 AND abs(model.weights[1][6]-0.989156173997854)<1e-10
 AND abs((reports[2]->>'\$.coefficients[6].std_error')::DOUBLE-0.327874313808626)<1e-10,
 'VARX fit OK',error('VARX fit')) FROM fitted;
COPY (SELECT model FROM fitted) TO '$out/model.parquet' (FORMAT parquet);
SQL
plain() { "${DUCKDB_BIN:-duckdb}" -bail -init /dev/null -list -noheader \
 -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet; LOAD json' \
 -cmd '.read core.sql' -cmd "CREATE TEMP TABLE f AS FROM '$out/model.parquet'" "$@"; }
plain <<'SQL'
SELECT IF(count(*)=3 AND countif(series=['a','b'])=3
 AND abs(max(prediction[1]) FILTER(horizon=1)-3.08880156461485)<1e-10
 AND abs(max(prediction[2]) FILTER(horizon=3)-2.61721031554932)<1e-10
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'VARX replay OK',error('VARX replay')) FROM ml_stat_forecast_varx((SELECT model FROM f),['u','v'],[[1,0],[0,1],[2,-1]]);
SQL
for args in "['v','u'],[[1,0]]" "['u','v'],[[1,NULL]]" "['u','v'],[[0]]" "['u','v'],[]"; do
 if msg=$(plain -c "FROM ml_stat_forecast_varx((SELECT model FROM f),$args)" 2>&1); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'forecast_var: invalid' >/dev/null
done
for args in "['u'],[[1]]" "['a'],xs" "['u'],list_transform(xs,lambda r:[NULL])"; do
 if msg=$(cli -c "WITH t AS (SELECT list([i%3,i%7] ORDER BY i) ys,list([i] ORDER BY i) xs FROM range(20) t(i)) SELECT * FROM t,LATERAL ml_stat_fit_varx(['a','b'],ys,1,$args)" 2>&1); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'fit_var: expected' >/dev/null
done
