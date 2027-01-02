#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
DUCKDB_BIN=${DUCKDB_BIN:-duckdb}
DUCKDB=$DUCKDB_BIN
export DUCKDB_BIN DUCKDB
mkdir -p artifacts
out=$(mktemp -d artifacts/suite.XXXXXXXX)
cli() { "$DUCKDB_BIN" -bail -init /dev/null -list "$@"; }
check="FROM duckdb_functions() WHERE database_name='temp' AND starts_with(function_name,'ml_stat_')"
cli -cmd "SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet; LOAD json" -cmd '.read core.sql' \
 -cmd '.read tests/formula.sql' \
 -c "SELECT IF(count(*)=68 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),'Core OK',error('core')) $check"
cli -unsigned -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' \
 -cmd '.read tests/concordance.sql' -cmd '.read tests/cox_ph.sql' \
 -cmd '.read tests/criteria.sql' \
 -c "COPY criteria_reports TO '$out/criteria.parquet' (FORMAT PARQUET); SELECT IF(count(*)=114,'Suite OK',error('suite')) $check; COPY ph TO '$out/ph.parquet' (FORMAT PARQUET); COPY diag TO '$out/diag.parquet' (FORMAT PARQUET)"
cli -cmd "SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet; LOAD json" -cmd '.read core.sql' \
 -c "CREATE TEMP TABLE ph AS FROM '$out/ph.parquet'; CREATE TEMP TABLE d AS FROM ml_stat_cox_ph_long((SELECT tests FROM ph),(SELECT residuals FROM ph)); SELECT IF(count(*)=40 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded) AND NOT EXISTS (FROM d EXCEPT ALL FROM '$out/diag.parquet'),'PH replay OK',error('PH replay')) FROM d"
cli -cmd "SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet; LOAD json" -cmd '.read core.sql' \
 -c "SELECT IF(count(ml_stat_criteria(report).bic)=4 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),'Criteria replay OK',error('criteria replay')) FROM '$out/criteria.parquet'"
if cli -cmd '.read core.sql' -c "SELECT ml_stat_criteria(json_merge_patch(report,json_object('bic',0))) FROM '$out/criteria.parquet' WHERE family='logit'" > "$out/invalid.log" 2>&1; then exit 1; fi
grep -F 'criteria: unsupported or inconsistent' "$out/invalid.log" >/dev/null
cli -unsigned -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' \
 -c "CREATE TEMP TABLE obs AS SELECT list([if(i=4,NULL,i),i+(i*i%7)] ORDER BY i) x0,list(2*i+i*i%11 ORDER BY i) y0 FROM range(1,17) r(i);
CREATE TEMP TABLE fit AS FROM ml_stat_fit_ols(['x','z'],[[],[]],(SELECT x0 FROM obs),(SELECT y0 FROM obs));
COPY (SELECT row_ids,report FROM fit) TO '$out/ols.parquet' (FORMAT PARQUET)"
cli -cmd "SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet; LOAD json" -cmd '.read core.sql' \
 -c "CREATE TEMP TABLE fit AS FROM '$out/ols.parquet';
 SELECT IF(count(*)=15 AND countif(row_id=4)=0 AND max(qq_rank)=15
 AND countif(row_id=1 AND qq_rank=1 AND abs(rstudent+1.7496363524577)<1e-9
 AND abs(dffits+1.15155807330592)<1e-9 AND abs(scale_location-1.27134494504598)<1e-9)=1
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'OLS plot replay OK',error('OLS plot replay')) FROM ml_stat_ols_plot((SELECT row_ids FROM fit),(SELECT report FROM fit))"
if cli -cmd '.read core.sql' -c "FROM ml_stat_ols_plot((SELECT list_reverse(row_ids) FROM '$out/ols.parquet'),(SELECT report FROM '$out/ols.parquet'))" > "$out/ols-invalid.log" 2>&1; then exit 1; fi
grep -F 'ols plot: invalid' "$out/ols-invalid.log" >/dev/null
for f in tests/*.sh; do
 case "$f" in tests/suite.sh) continue;; tests/forest.sh) [ "${BROWSER_TEST:-0}" = 1 ] || continue;; esac
 echo "$f"
 sh "$f"
done
