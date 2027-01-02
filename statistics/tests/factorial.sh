#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli() { "${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' "$@"; }
cli <<'SQL'
CREATE TEMP TABLE results AS SELECT r.* FROM (VALUES ('I'),('III')) v(method),
 LATERAL ml_stat_factorial([2,3,1,7,4,6,3,5,6],[1,1,1,1,2,2,2,2,2],[1,1,1,2,1,1,2,2,2],[],method) r;
SELECT IF(count(*)=6 AND countif(term='B' AND ss_type='I' AND abs(sum_sq-5.755128205128)<1e-9)=1
 AND countif(term='B' AND ss_type='III' AND abs(sum_sq-10.051282051282)<1e-9)=1
 AND countif(term='A:B' AND df_error=5 AND abs(p_value-.04021061795142)<1e-9
 AND abs(partial_eta_squared-.60235294117647)<1e-9)=2,'factorial OK',error('factorial tests')) FROM results;
SELECT IF(count(*)=4 AND countif(term='adjust_1' AND abs(sum_sq-1.852564102564)<1e-9)=1
 AND countif(term='A:B' AND abs(sum_sq-14.667535853977)<1e-9 AND df_error=4)=1,
 'adjusted OK',error('ANCOVA')) FROM ml_stat_factorial([2,3,1,7,4,6,3,5,6],[1,1,1,1,2,2,2,2,2],[1,1,1,2,1,1,2,2,2],[[2,4,1,3,5,1,4,2,1]],'III');
SELECT IF(count(*)=3 AND countif(term='A' AND df=2 AND df_error=6)=1,'multi OK',error('multi'))
 FROM ml_stat_factorial([1,2,3,4,1,3,2,4,3,4,5,7],['a','b','c','a','b','c','a','b','c','a','b','c'],[1,1,1,2,2,2,1,1,1,2,2,2]);
SQL
reject() {
 if result=$(cli -c "FROM ml_stat_factorial($1)" 2>&1); then exit 1; fi
 printf '%s\n' "$result" | grep -F "${2:-factorial:}" >/dev/null
}
reject "[2,3,1,7,4,6,3,5,6],[1,1,1,1,2,2,2,2,2],[1,1,1,2,1,1,2,2,2],[],'II'"
reject '[2,3,1,7,4,6,3,5,6],[1,1,1,1,2,2,2,2,2],[1,1,1,2,1,1,2,2,2],[[1,2]]'
reject '[1,2,NULL,4,5,6],[1,1,1,2,2,2],[1,2,2,1,2,2]'
reject '[1,2,3,4,5,6],[1,1,1,1,2,2],[1,1,2,2,1,1]' 'rank deficient'
