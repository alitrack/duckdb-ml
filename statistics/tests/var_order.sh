#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli() { "${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' "$@"; }
cli <<'SQL'
CREATE TEMP TABLE sample AS SELECT list([sin(i*.7)+i%5,cos(i*.31)+i%7] ORDER BY i) AS obs FROM range(80) t(i);
CREATE TEMP TABLE orders AS FROM ml_stat_var_order(['a','b'],(SELECT obs FROM sample),4);-- vars::VARselect, constant term, common comparison sample.
SELECT IF(count(*)=4 AND countif(n_used=76)=4
 AND list(lag_order ORDER BY lag_order) FILTER(best_aic)=[4]
 AND list(lag_order ORDER BY lag_order) FILTER(best_hq)=[4]
 AND list(lag_order ORDER BY lag_order) FILTER(best_bic)=[3]
 AND list(lag_order ORDER BY lag_order) FILTER(best_fpe)=[4]
 AND abs(max(aic) FILTER(lag_order=1)-2.4358853421987972)<1e-10
 AND abs(max(hq) FILTER(lag_order=2)-2.4063018813364443)<1e-10
 AND abs(min(bic)-2.5121848678650953)<1e-10
 AND abs(min(fpe)-7.2093095321586294)<1e-10,'VAR order OK',error('criteria')) FROM orders;
SELECT IF(n_used=77 AND model.lag_order=3,'VAR refit OK',error('refit'))
 FROM ml_stat_fit_var(['a','b'],(SELECT obs FROM sample),(SELECT lag_order FROM orders WHERE best_bic));
SQL
for k in NULL 0 1.5 2 33; do
 if msg=$(cli -c "FROM ml_stat_var_order(['a','b'],[[1,3],[1,2],[4,5],[1,5],[2,6],[6,1]],$k)" 2>&1); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'var_order: expected' >/dev/null
done
