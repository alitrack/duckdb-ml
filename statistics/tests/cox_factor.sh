#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
mkdir -p artifacts
out=$(mktemp -d artifacts/factor.XXXXXXXX)
run_factor() {
 "$cli" ${agent_flag:-} -bail -noheader -list -init /dev/null -unsigned -cmd "LOAD '$ML_EXTENSION'" \
  -cmd '.read methods/cox_factor.sql' "$@"
}
run_factor < tests/cox_factor.sql
reject() {
 if run_factor -c "FROM ml_stat_cox_factor($1)" >"$out/error.log" 2>&1; then exit 1; fi
 grep -Fq "cox_factor: $2" "$out/error.log" || { cat "$out/error.log" >&2; exit 1; }
}
base="'stage',['a','b'],['a','b'],'a',[1,2],[1,0]"
reject "$base,[],NULL" 'invalid ties'
reject "$base,[],'exact'" 'invalid ties'
reject "'g',['a','b'],['a','a'],'a',[1,2],[1,0]" 'invalid levels'
reject "'g',['a','b'],['a','b'],'c',[1,2],[1,0]" 'invalid levels'
reject "'g',['a','c'],['a','b'],'a',[1,2],[1,0]" 'unknown level'
reject "$base,[[1],[NULL]]" 'empty level'
reject "$base,[[1],[1,2]]" 'inconsistent dimensions'
reject "$base,[[1],['NaN'::DOUBLE]]" 'nonfinite adjustment'
reject "'g',['a',NULL],['a','b'],'a',[1,0],[1,0]" 'invalid outcome'
printf 'Factor checks OK\n'
