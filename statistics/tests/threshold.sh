#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli() { "${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' "$@"; }
cli <<'SQL'
CREATE TEMP TABLE grid AS FROM ml_stat_threshold([1,2,3,4,5,6,7],[1,3,2,5,8,9,13],[3,4,5]);
SELECT IF(count(*)=3 AND list(knot ORDER BY fit_rank)=[3,4,5] AND bool_and(n_used=7), 'threshold grid OK',error('grid')) FROM grid;
SELECT IF(count(*)=1 AND bool_and(abs(at_knot-2.5)<1e-10 AND abs(slope_left-.5)<1e-10 AND abs(slope_right-2.5)<1e-10
 AND abs(se_left-.54281014834181)<1e-10 AND abs(se_right-.263899331455874)<1e-10 AND abs(residual_ss-3)<1e-10),
 'threshold slopes OK',error('slopes')) FROM grid WHERE fit_rank=1;
SELECT IF(abs(at_knot-4.4)<1e-10 AND abs(slope_left-1.128571428571428)<1e-10 AND abs(slope_right-2.728571428571428)<1e-10
 AND abs(residual_ss-4.257142857142856)<1e-10 AND (report->>'df_residual')::INT=3,'threshold adjusted OK',error('adjusted'))
 FROM ml_stat_threshold(range(1,8),[1,3,2,5,8,9,13],[4],[[0,1,0,1,0,1,0]]);
SELECT IF(list(knot ORDER BY g)=[3,5],'threshold groups OK',error('groups')) FROM (SELECT g,knot,fit_rank FROM (values(1,[1,3,2,5,8,9,13]),(2,[1,2,4,3,5,11,18])) v(g,y), lateral ml_stat_threshold(range(1,8),y,[3,4,5]) order by g,knot) WHERE fit_rank=1;
SQL
reject() {
 if result=$(cli -c "FROM ml_stat_threshold($1)" 2>&1); then exit 1; fi
 printf '%s\n' "$result" | grep -F "${2:-threshold:}" >/dev/null
}
reject 'range(7),range(6),[3]'
reject 'range(7),range(7),[]'
reject 'range(7),range(7),[0,3]'
reject 'range(7),range(7),[3,6]'
reject 'range(7),range(7),[3,3]'
reject 'range(7),range(7),[3,NULL]'
reject '[1,2,NULL,4],range(4),[2]'
reject 'range(7),range(7),[3],[[1,2]]'
reject 'range(7),range(7),[3]' 'perfect or numerically perfect fit'
