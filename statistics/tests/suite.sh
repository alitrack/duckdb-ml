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
 -c "SELECT IF(count(*)=57 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),'Core OK',error('core')) $check"
cli -unsigned -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' \
 -cmd '.read tests/concordance.sql' -cmd '.read tests/cox_ph.sql' \
 -cmd '.read tests/criteria.sql' \
 -c "COPY criteria_reports TO '$out/criteria.parquet' (FORMAT PARQUET); SELECT IF(count(*)=91,'Suite OK',error('suite')) $check; COPY ph TO '$out/ph.parquet' (FORMAT PARQUET); COPY diag TO '$out/diag.parquet' (FORMAT PARQUET)"
cli -cmd "SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet; LOAD json" -cmd '.read core.sql' \
 -c "CREATE TEMP TABLE ph AS FROM '$out/ph.parquet'; CREATE TEMP TABLE d AS FROM ml_stat_cox_ph_long((SELECT tests FROM ph),(SELECT residuals FROM ph)); SELECT IF(count(*)=40 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded) AND NOT EXISTS (FROM d EXCEPT ALL FROM '$out/diag.parquet'),'PH replay OK',error('PH replay')) FROM d"
cli -cmd "SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet; LOAD json" -cmd '.read core.sql' \
 -c "SELECT IF(count(ml_stat_criteria(report).bic)=4 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),'Criteria replay OK',error('criteria replay')) FROM '$out/criteria.parquet'"
if cli -cmd '.read core.sql' -c "SELECT ml_stat_criteria(json_merge_patch(report,json_object('bic',0))) FROM '$out/criteria.parquet' WHERE family='logit'" > "$out/invalid.log" 2>&1; then exit 1; fi
grep -F 'criteria: unsupported or inconsistent' "$out/invalid.log" >/dev/null
for f in tests/*.sh; do
 case "$f" in tests/suite.sh) continue;; tests/forest.sh) [ "${BROWSER_TEST:-0}" = 1 ] || continue;; esac
 echo "$f"
 sh "$f"
done