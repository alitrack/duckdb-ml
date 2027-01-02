#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
mkdir -p artifacts
out=$(mktemp -d artifacts/subgroup.XXXXXXXX)
db() {
 "$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader -unsigned -cmd "LOAD '$ML_EXTENSION'" \
 -cmd '.read methods/subgroup.sql' "$@"
}
db -cmd '.read tests/subgroup.sql' -c "COPY forest TO '$out/forest.parquet' (FORMAT PARQUET)"
"$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader \
 -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet' \
 -c "SELECT IF(count(*)=12 AND count(DISTINCT (method,row_id))=12 AND count(ratio)=12
 AND NOT EXISTS (FROM duckdb_extensions() WHERE loaded AND extension_name='ml'),
 'Forest reload OK',error('reload mismatch')) FROM read_parquet('$out/forest.parquet')"
reject() {
 expected=$1
 shift
 if "$@" >"$out/error" 2>&1; then exit 1; fi
 grep -F "$expected" "$out/error" >/dev/null || { cat "$out/error"; exit 1; }
}
reject 'unknown level' db -c "FROM ml_stat_subgroup_forest('logit','g',['a','b'],['z'],[NULL],[1])"
reject 'unknown level' db -c "FROM ml_stat_subgroup_forest('logit','g',['a','a'],['a'],[1],[1])"
reject 'invalid method' db -c "FROM ml_stat_subgroup_forest('efron','g',['a','b'],['a'],[1],[1],[0])"
reject 'invalid method' db -c "FROM ml_stat_subgroup_forest('logit','g',['a','b'],['a'],[1],[NULL])"
reject 'invalid method' db -c "FROM ml_stat_subgroup_forest('logit','g',['a','b'],['a','b'],[1,2],[0,1],[],[[1],[2,3]])"
reject 'invalid method' db -c "FROM ml_stat_subgroup_forest('gaussian','g',['a','b'],['a'],[1],['NaN'::DOUBLE])"
reject 'trend scores' db -c "SELECT ml_stat_trend_scores(['a'],['a','b'],[1,1])"
reject 'trend scores' db -c "SELECT ml_stat_trend_scores(['c'],['a','b'])"
reject 'invalid method' db -c "FROM ml_stat_subgroup_forest('poisson','g',['a','b'],['a'],[1],[-1])"
reject 'invalid method' db -c "FROM ml_stat_subgroup_forest('quasipoisson','g',['a','b'],['a'],[1],[1.5])"
