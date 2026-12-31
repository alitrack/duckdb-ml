#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
mkdir -p artifacts
out=$(mktemp -d artifacts/power.XXXXXXXX)
cli() { "${DUCKDB_BIN:-duckdb}" -bail -init /dev/null -list -noheader "$@"; }
cli -unsigned -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' -c "
CREATE TEMP TABLE data0 AS SELECT list(x ORDER BY i) AS xs,list(1+x/3+sin(x)+cos(i)/4 ORDER BY i) AS y
 FROM (SELECT i,i/4.0 AS x FROM range(1,33) t(i));
CREATE TEMP TABLE basis AS FROM ml_stat_power_basis('x',[-1,0.5,2],(SELECT xs FROM data0));
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_ols((SELECT names FROM basis),(SELECT levels FROM basis),
 (SELECT features FROM basis),(SELECT y FROM data0));
COPY (SELECT exponents,dictionary,model FROM basis CROSS JOIN fitted) TO '$out/model.parquet' (FORMAT PARQUET);"
replay() {
 cli -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet;' \
     -cmd '.read core.sql' "$@"
}
# R 4.3.3 lm(y ~ I(x^(-1)) + I(x^0.5) + I(x^2)), predict.lm with both intervals.
replay -c "CREATE TEMP TABLE saved AS FROM '$out/model.parquet';
CREATE TEMP TABLE grid AS FROM ml_stat_power_basis('x',(SELECT exponents FROM saved),[0.125,0.25,1,2,4,8,9]);
CREATE TEMP TABLE scores AS FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),
 (SELECT names FROM grid),(SELECT features FROM grid));
SELECT IF(count(*)=7 AND countif(abs(fit-a)<1e-8 AND abs(conf_low-b)<1e-8 AND abs(conf_high-c)<1e-8
 AND abs(pred_low-d)<1e-8 AND abs(pred_high-e)<1e-8)=7
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'Power replay OK',error('interval mismatch')) FROM scores FULL JOIN (VALUES
(1,-2.55307629100385,-5.01309591361117,-0.0930566683965344,-5.17672971973478,0.0705771377270699),
(2,0.970020099718099,0.101869215710054,1.83817098372614,-0.289164846142683,2.22920504557888),
(3,2.49287801030608,2.11605488187124,2.86970113874092,1.50603636110298,3.47971965950918),
(4,2.03681190735285,1.78179517456827,2.29182864013743,1.0897668691004,2.98385694560531),
(5,1.83117850285342,1.58315329115827,2.07920371454857,0.885992131752516,2.77636487395432),
(6,4.88837138212194,4.42948856270722,5.34725420153667,3.86737470610753,5.90936805813636),
(7,6.32293566686791,5.58426538673375,7.06160594700207,5.14926852784086,7.49660280589496)) ref(row_id,a,b,c,d,e) USING(row_id);
SELECT IF(features IS NOT DISTINCT FROM [[-27,1,9],[0,1,0],[8,1,4],[NULL,1,NULL]]
 AND exponents=[3,0,2] AND ml_stat_formula(['x'],'x','I','-1')='I(x^-1)',
 'Power basis OK',error('signed powers')) FROM ml_stat_power_basis('x',[3,0,2],[-3,0,2,NULL]);"
reject() {
 if replay -c "$2" >"$out/error" 2>&1; then exit 1; fi
 grep -F "$1" "$out/error" >/dev/null || { cat "$out/error"; exit 1; }
}
reject 'power: nonfinite result' "FROM ml_stat_power_basis('x',[0.5],[-1])"
reject 'power: nonfinite result' "FROM ml_stat_power_basis('x',[-1],[0])"
reject 'power: nonfinite result' "FROM ml_stat_power_basis('x',[2],[1e200])"
reject 'power: invalid exponents' "FROM ml_stat_power_basis('x',[2,2],[1])"
reject 'power: invalid exponents' "FROM ml_stat_power_basis('x',[1,NULL],[1])"
reject 'power: nonfinite input' "FROM ml_stat_power_basis('x',[0],['Inf'::DOUBLE])"
reject 'design: invalid dictionary' "CREATE TEMP TABLE saved AS FROM '$out/model.parquet';
CREATE TEMP TABLE grid AS FROM ml_stat_power_basis('x',(SELECT list_reverse(exponents) FROM saved),[0.125,0.25,1,2,4,8,9]);
CREATE TEMP TABLE scores AS FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),
 (SELECT names FROM grid),(SELECT features FROM grid));"
