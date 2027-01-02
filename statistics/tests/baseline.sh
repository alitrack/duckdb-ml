#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli() { "${DUCKDB_BIN:-duckdb}" -unsigned -bail -init /dev/null -list -noheader -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' "$@"; }
out=$(mktemp -d)
trap 'rm -f "$out/model.parquet"; rmdir "$out"' EXIT
cli <<SQL
CREATE TEMP TABLE fits AS FROM ml_stat_fit_naive([1,2,NULL,4,5,NULL],2)
 UNION ALL FROM ml_stat_fit_mean([1,2,NULL,4,5,NULL]);
SELECT IF(n_used=2 AND fitted IS NOT DISTINCT FROM [NULL,NULL,1,2,1,4]
 AND residuals IS NOT DISTINCT FROM [NULL,NULL,NULL,2,4,NULL], 'seasonal OK',error('seasonal fit'))
 FROM fits WHERE model.kind='naive-v1';
COPY (SELECT model FROM fits) TO '$out/model.parquet' (FORMAT PARQUET);
SQL
plain() { "${DUCKDB_BIN:-duckdb}" -bail -init /dev/null -list -noheader \
 -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet; LOAD json' \
 -cmd '.read core.sql' -cmd "CREATE TEMP TABLE f AS FROM '$out/model.parquet'" "$@"; }
plain <<'SQL'
SELECT IF(n_used=2 AND model.levels=[6] AND abs(model.scale-sqrt(10))<1e-12,
 'naive OK',error('naive fit')) FROM ml_stat_fit_naive([0,NULL,2,6]);
SELECT IF(count(*)=6 AND countif(kind='naive-v1' AND prediction=CASE WHEN horizon=2 THEN 4 ELSE 5 END
 AND abs(std_error-sqrt(IF(horizon=3,20,10)))<1e-10 AND (horizon<>1 OR abs(lower80-0.9473781139244979)<1e-10))=3
 AND countif(kind='mean-v1' AND prediction=3 AND abs(upper95-9.496141318125549)<1e-9
 AND abs(lower80+0.3430316630666077)<1e-9)=3
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'baseline replay OK',error('baseline replay')) FROM
 (SELECT f.model.kind AS kind,p.* FROM f,LATERAL ml_stat_forecast_baseline(f.model,3) p);
SQL
for h in 0 1.5 NULL 10001; do
 if msg=$(plain -c "FROM ml_stat_forecast_baseline((SELECT first(model) FROM f),$h)" 2>&1); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'baseline: invalid' >/dev/null
done
for args in 'naive([1,2],1.5)' 'naive([1,NULL,2,NULL],2)' 'naive([1,NULL])' 'naive([1,2],0)' 'mean([1,NULL])'; do
 if msg=$(cli -c "SELECT fitted FROM ml_stat_fit_$args" 2>&1); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'Invalid Input' >/dev/null
done
