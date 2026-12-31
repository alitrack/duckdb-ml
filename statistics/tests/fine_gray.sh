#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
mkdir -p artifacts
out=$(mktemp -d artifacts/fg.XXXXXXXX)
run_gray() {
 "$cli" ${agent_flag:-} -bail -noheader -list -init /dev/null -unsigned -cmd "LOAD '$ML_EXTENSION'" \
  -cmd '.read methods/fine_gray.sql' "$@"
}
run_gray < tests/fine_gray.sql
reject() {
 if run_gray -c "FROM ml_stat_fine_gray($1)" >"$out/error.log" 2>&1; then exit 1; fi
 grep -Fq "$2" "$out/error.log" || { cat "$out/error.log" >&2; exit 1; }
}
reject "['x'],[1,2],[1.5,0],[[0],[1]]" 'invalid event code'
reject "['x'],[1,2],[1,0],[[0],[1]],1.5" 'invalid target'
reject "['x'],[1,2],[1,0],[[0],[1]],3" 'observed target'
reject "['x'],[0,2],[1,0],[[0],[1]]" 'positive times'
reject "['x'],[1,2],[1,0],[[0],[1,2]]" 'aligned rows'
reject "['x'],[1,2],[1,0],[[0],[0]]" 'rank-deficient'
reject "['x0','x0'],[1,1,1,2,2,2,3,3,4,4,5,6],[1,0,3,3,1,0,1,3,0,1,3,1],[[0,1],[1,2],[0,-1],[1,0],[1,-1],[1,1],[0,0],[0,1],[1,0],[1,2],[0,0],[0,-1]],1" 'invalid feature names'
printf '%s\n' 'Fine-Gray invalid inputs OK'
