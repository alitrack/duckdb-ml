#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
mkdir -p artifacts
out=$(mktemp -d artifacts/gam.XXXXXXXX)
cli() { "${DUCKDB_BIN:-duckdb}" -bail -init /dev/null -list -noheader "$@"; }
cli -unsigned -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' -c "
CREATE TEMP TABLE inputs AS SELECT list(x ORDER BY i) AS xs,list(sin(7*x)+0.22*cos(i*2.1)+0.15*sin(i*0.7) ORDER BY i) AS ys FROM (SELECT i,i/64.0 AS x FROM range(1,65) t(i));
COPY (FROM ml_stat_fit_gam_gaussian((SELECT xs FROM inputs),(SELECT ys FROM inputs))) TO '$out/model.parquet' (FORMAT PARQUET);"
replay() {
 cli -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet;' \
     -cmd '.read core.sql' "$@"
}
# R 4.3.3, mgcv 1.9-1, gam(y ~ s(x,bs='tp',k=10), method='GCV.Cp',
# control=gam.control(mgcv.tol=1e-12)), predict on the seven points below.
replay -c "CREATE TEMP TABLE saved AS FROM '$out/model.parquet';
SELECT IF(n=64 AND k=10 AND abs(edf-6.51298813997776)<1e-5 AND abs(gcv-0.0438491970929006)<1e-8,
 'GAM diagnostics OK',error('gam diagnostics')) FROM saved;
CREATE TEMP TABLE predictions AS FROM ml_stat_score_gam_gaussian((SELECT model FROM saved),[-0.2,0,0.15,0.43,0.75,1,1.3]);
SELECT IF(count(*)=7 AND countif(abs(fit-expected)<1e-6)=7
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'GAM replay OK',error('gam replay')) FROM predictions FULL JOIN (VALUES
(1,-0.804602716387046),
(2,0.16978352153863),
(3,0.832956843213408),
(4,0.127656415415353),
(5,-0.834009678067033),
(6,0.639010001328885),
(7,2.61192819466938)) ref(row_id,expected) USING(row_id);"
reject() {
 if replay -c "$2" >"$out/error" 2>&1; then exit 1; fi
 grep -F "$1" "$out/error" >/dev/null || { cat "$out/error"; exit 1; }
}
reject 'gam: invalid model' "FROM ml_stat_score_gam_gaussian((SELECT struct_update(model,weights:=[1.0]) FROM '$out/model.parquet'),[1]);"
reject 'gam: expected finite' "FROM ml_stat_score_gam_gaussian((SELECT model FROM '$out/model.parquet'),[1,NULL]);"
