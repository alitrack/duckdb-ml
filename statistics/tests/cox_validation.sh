#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
run_validation() {
 "$cli" ${agent_flag:-} -bail -noheader -list -init /dev/null -unsigned -cmd "LOAD '$ML_EXTENSION'" \
   -cmd '.read methods/bootstrap.sql' -cmd '.read methods/cox_validation.sql' -cmd '.read methods/cox_calibration.sql' "$@"
}
run_validation < tests/cox_validation.sql
run_validation < tests/cox_calibration.sql
for args in '0,4' '9,4' '6,1' '6,2.5'; do
  if run_validation -c "FROM ml_stat_calibrate_cox([1,2,3,4,5,6,7,8],[1,1,1,1,1,0,0,0],[[1],[0],[0],[1],[1],[0],[1],[0]],$args,100)" >/dev/null 2>&1; then exit 1; fi
done
if run_validation -c 'FROM ml_stat_validate_cox([1,2],[0,0],[[1],[1]],100)' >/dev/null 2>&1; then exit 1; fi
for method in "'exact'" NULL; do
  if run_validation -c "FROM ml_stat_validate_cox([1,1,1,1,3,3],[1,1,1,0,0,0],[[1],[1],[0],[0],[1],[0]],100,42,$method)" >/dev/null 2>&1; then exit 1; fi
done
