#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli() { "${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' "$@"; }
out=$(mktemp -d)
trap 'rm -f "$out/model.parquet"; rmdir "$out"' EXIT
cli <<SQL
create temp table seq as select list(i%9+sin(i) order by i) obs from range(100)t(i);
create temp table f as from ml_stat_fit_ses((select obs from seq));
SELECT IF(n_used=100 AND df_residual=98 AND alpha_estimated AND initial_estimated
 AND model.alpha=0.0001 AND abs(initial_level-3.963789669475459)<1e-9
 AND abs(sse-733.9958160836933)<1e-8 AND abs(model.level-3.963793560573487)<1e-9,
 'SES fit OK',error('SES fit')) FROM f;
SELECT IF(abs(model.alpha-0.88261790282)<1e-6 AND df_residual=99 AND NOT initial_estimated,
 'SES profile OK',error('SES profile')) FROM ml_stat_fit_ses((SELECT obs FROM seq),NULL,0);
SELECT IF(fitted=[2,2,3] AND residuals=[0,2,3] AND model.level=4.5 AND sse=13 AND df_residual=3,
 'SES fixed OK',error('SES fixed')) FROM ml_stat_fit_ses([2,4,6],0.5,2);
COPY (SELECT model FROM f) TO '$out/model.parquet' (FORMAT parquet);
SQL
plain() { "${DUCKDB_BIN:-duckdb}" -bail -init /dev/null -list -noheader \
 -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet; LOAD json' \
 -cmd '.read core.sql' -cmd "CREATE TEMP TABLE f AS FROM '$out/model.parquet'" "$@"; }
plain <<'SQL'
SELECT IF(count(*)=3 AND countif(horizon=3 AND abs(lower80-0.4565183619171171)<1e-9
 AND abs(upper95-9.327708098273611)<1e-9 AND abs(std_error-2.736741378928391)<1e-9)=1
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'SES replay OK',error('SES replay')) FROM ml_stat_forecast_ses((SELECT model FROM f),3);
SQL
for h in 0 1.5 NULL 10001; do
 if msg=$(plain -c "FROM ml_stat_forecast_ses((SELECT model FROM f),$h)" 2>&1); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'SES: invalid' >/dev/null
done
for args in '[1,2]' '[1,NULL,3]' '[1,2,3],1.1'; do
 if msg=$(cli -c "FROM ml_stat_fit_ses($args)" 2>&1); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'Invalid Input' >/dev/null
done
