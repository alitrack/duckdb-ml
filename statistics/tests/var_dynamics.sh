#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli() { "${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' "$@"; }
cli <<'SQL'
CREATE TEMP TABLE sample AS SELECT list([sin(i*.7)+i%5,cos(i*.31)+i%7] ORDER BY i) AS obs FROM range(80) t(i);
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_var_interval(['a','b'],(SELECT obs FROM sample),2);
CREATE TEMP TABLE reversed_fit AS FROM ml_stat_fit_var_interval(['b','a'],(SELECT list_transform(obs,lambda r:[r[2],r[1]]) FROM sample),2);CREATE TEMP TABLE effects AS FROM ml_stat_var_dynamics((SELECT interval_model FROM fitted),3);CREATE TEMP TABLE swapped AS FROM ml_stat_var_dynamics((SELECT interval_model FROM reversed_fit),3);
SELECT IF(count(*)=12 AND countif(fevd_horizon=irf_lag+1)=12
 AND abs(max(irf) FILTER(response='a' AND impulse='b' AND irf_lag=1)+0.00356800794416925)<1e-11
 AND abs(max(orthogonal_irf) FILTER(response='b' AND impulse='a' AND irf_lag=0)-0.0642731105774809)<1e-11
 AND abs(max(fevd) FILTER(response='b' AND impulse='a' AND fevd_horizon=3)-0.00960028375182557)<1e-11,
 'VAR dynamics OK',error('VAR response mismatch')) FROM effects;
SELECT IF(count(*)=6 AND max(abs(total-1))<1e-12,'VAR shares OK',error('VAR shares'))
 FROM (SELECT response,fevd_horizon,sum(fevd) AS total FROM effects GROUP BY ALL);
SELECT IF(count(*)=12 AND max(abs(a.irf-b.irf))<1e-11
 AND max(abs(a.fevd-b.fevd))>0.0001 AND max(abs(a.orthogonal_irf-b.orthogonal_irf))>0.01,
 'VAR ordering OK',error('VAR ordering')) FROM effects a JOIN swapped b USING(response,impulse,irf_lag);
SQL
for h in 0 1.5 10001; do
 if msg=$(cli <<SQL 2>&1
CREATE TEMP TABLE sample AS SELECT list([sin(i*.7)+i%5,cos(i*.31)+i%7] ORDER BY i) AS obs FROM range(80) t(i);
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_var_interval(['a','b'],(SELECT obs FROM sample),2);
FROM ml_stat_var_dynamics((SELECT interval_model FROM fitted),$h);
SQL
 ); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'VAR dynamics:' >/dev/null
done
