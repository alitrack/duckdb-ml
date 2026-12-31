#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
mkdir -p artifacts
out=$(mktemp -d artifacts/screen.XXXXXXXX)
run_screen() {
 "$cli" ${agent_flag:-} -bail -noheader -list -init /dev/null -unsigned -cmd "LOAD '$ML_EXTENSION'" \
  -cmd '.read methods/cox_screen.sql' "$@"
}
run_screen < tests/cox_screen.sql
reject() {
 if run_screen -c "FROM ml_stat_cox_screen($1)" >"$out/error.log" 2>&1; then exit 1; fi
 grep -Fq "cox_screen: $2" "$out/error.log" || { cat "$out/error.log" >&2; exit 1; }
}
reject "['a','a'],[1],[1],[[1,2]]" 'invalid feature names'
reject "[' '],[1],[1],[[1]]" 'invalid feature names'
reject "['x'],[1],[1],[[1,2]]" 'inconsistent dimensions'
reject "['x'],[1,2],[1],[[1]]" 'inconsistent dimensions'
reject "['x'],[0],[1],[[1]]" 'invalid survival outcome'
reject "['x'],[1],[NULL],[[1]]" 'invalid survival outcome'
reject "['x'],[1],[2],[[1]]" 'invalid survival outcome'
reject "['x'],[1],[1],[[1]],'exact'" 'invalid ties'
reject "['x'],[1],[1],[[1]],NULL" 'invalid ties'
printf 'Screen input checks OK\n'
