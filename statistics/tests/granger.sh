#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli() { "${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' "$@"; }
cli <<'SQL'
-- lmtest 0.9-40, grangertest(b ~ a, order=2) and reverse, first 100 samples.
CREATE TEMP TABLE series AS SELECT list(x ORDER BY i) AS a,list(y ORDER BY i) AS b
FROM (SELECT i,cos(i*.7)+i%4+((i*i+11*i)%53)/41 AS x,((i*i+7*i)%37)/19+sin(i)+i%9+0.3*cos((i-1)*.7) AS y FROM range(203) t(i));
SELECT IF(lag_order=2 AND n_used=98 AND df1=2 AND df2=93
 AND abs(f_statistic-5.499900968577456)<1e-10 AND abs(p_value-.005526437848199336)<1e-12,
 'Granger forward OK',error('forward')) FROM ml_stat_granger((SELECT a[:100] FROM series),(SELECT b[:100] FROM series),2);
SELECT IF(abs(f_statistic-8.300777145687707)<1e-10 AND abs(p_value-.0004819255492842285)<1e-12,
 'Granger reverse OK',error('reverse')) FROM ml_stat_granger((SELECT b[:100] FROM series),(SELECT a[:100] FROM series),2);
SQL
reject() {
 if result=$(cli -c "FROM ml_stat_granger($1)" 2>&1); then exit 1; fi
 printf '%s\n' "$result" | grep -F "$2" >/dev/null
}
reject '[1,2,3,4,5],[1,2,3,4,5],1.5' 'granger:'
reject '[1,2,NULL,4,5],[1,2,3,4,5],1' 'granger:'
reject '[1,2,3,4,5],[1,2,3,4],1' 'granger:'
reject '[1,2,3,4],[1,2,3,4],1' 'granger:'
reject 'range(200),range(200),33' 'granger:'
reject 'list_transform(range(40),lambda i:sin(i)+i%9+0.3*cos((i-1)*.7)),list_transform(range(40),lambda i:cos(i*.7)+i%4),5' 'perfect or numerically perfect fit'
