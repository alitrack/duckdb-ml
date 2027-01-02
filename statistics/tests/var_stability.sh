#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli() { "${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' "$@"; }
cli <<'SQL'
CREATE TEMP TABLE sample AS SELECT list([sin(i*.7)+i%5,cos(i*.31)+i%7] ORDER BY i) AS obs FROM range(80) t(i);
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_var(['a','b'],(SELECT obs FROM sample),2);
WITH result AS (SELECT ml_var_stability(to_json(model)::VARCHAR)::JSON AS d FROM fitted)
SELECT IF(count(*)=1 AND bool_and((d->>'stable')::BOOLEAN AND NOT (d->>'near_boundary')::BOOLEAN
 AND json_array_length(d,'$.roots')=4
 AND abs((d->>'spectral_radius')::DOUBLE-0.6145316362943213)<1e-11
 AND abs(abs((d->>'$.roots[0].imag')::DOUBLE)-0.6053654741439883)<1e-11),
 'VAR stability OK',error('VAR stability')) FROM result;
WITH cases AS (SELECT x,ml_var_stability(to_json({'kind':'var-intercept-v1','series':['a','b'],
 'lag_order':1,'history':[9,8],'weights':[[12,x,0],[7,0,0]]})::VARCHAR)::JSON AS d
 FROM (VALUES (0.0),(-1.0),(1.0),(0.999999999),(1.2)) t(x))
SELECT IF(countif((d->>'stable')::BOOLEAN=(abs(x)<1)
 AND (d->>'near_boundary')::BOOLEAN=(abs(1-abs(x))<=1e-8)
 AND abs((d->>'margin')::DOUBLE-(1-abs(x)))<1e-12)=5,
 'VAR boundary OK',error('VAR boundary')) FROM cases;
SQL
