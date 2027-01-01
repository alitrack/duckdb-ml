#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli() { "${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' "$@"; }
cli <<'SQL'
-- Reference values from tseries 0.10-61 with a stationary alternative.
CREATE TEMP TABLE walk AS
SELECT i,sum((i*i+3*i)%101-50) OVER (ORDER BY i) AS y FROM range(100) t(i);
SELECT IF(differences=0 AND lag_order=4 AND n_used=95 AND p_range='within'
 AND abs(statistic+2.556412433177236)<1e-10 AND abs(p_value-0.3461423226274912)<1e-10,
 'ADF default OK',error('default')) FROM ml_stat_adf((SELECT list(y ORDER BY i) FROM walk));
SELECT IF(lag_order=0 AND n_used=99 AND abs(p_value-0.09396371063893)<1e-10,
 'ADF zero lag OK',error('zero lag')) FROM ml_stat_adf((SELECT list(y ORDER BY i) FROM walk),0,0);
SELECT IF(differences=2 AND n_used=93 AND abs(statistic+6.177061963214398)<1e-10
 AND p_value=0.01 AND p_range='below','ADF lower OK',error('lower')) FROM ml_stat_adf((SELECT list(y ORDER BY i) FROM walk),2,4);
SELECT IF(p_value=0.99 AND p_range='above','ADF upper OK',error('upper'))
 FROM ml_stat_adf(list_transform(range(100),lambda i:pow(1.08,i)+sin(i)),0,0);
SQL
for args in 'NULL' '[1,2,NULL,4,5,6,7]' "[1,2,3,4,5,6,'Inf'::DOUBLE]" 'range(20),3' 'range(20),0.5' 'range(20),0,-1' 'range(20),0,1.5' 'range(200),0,63' 'range(10),0,3'; do
 if msg=$(cli -c "FROM ml_stat_adf($args)" 2>&1); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'adf: expected' >/dev/null
done
