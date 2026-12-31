#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
mkdir -p artifacts
out=$(mktemp -d artifacts/bs.XXXXXXXX)
cli() { "${DUCKDB_BIN:-duckdb}" -bail -init /dev/null -list -noheader "$@"; }
cli -unsigned -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' -c "
CREATE TEMP TABLE data0 AS SELECT list(x ORDER BY i) AS xs,list(1+x/3+sin(x)+cos(i)/4 ORDER BY i) AS y
 FROM (SELECT i,i*i/64.0-3 AS x FROM range(1,33) t(i));
CREATE TEMP TABLE spec AS FROM ml_stat_bs_knots((SELECT xs FROM data0),6);
CREATE TEMP TABLE basis AS FROM ml_stat_bs_basis('x',(SELECT knots FROM spec),(SELECT xs FROM data0));
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_ols((SELECT names FROM basis),(SELECT levels FROM basis),
 (SELECT features FROM basis),(SELECT y FROM data0));
COPY (SELECT knots,dictionary,model FROM spec CROSS JOIN fitted) TO '$out/model.parquet' (FORMAT PARQUET);"
replay() {
 cli -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet;' \
     -cmd '.read core.sql' "$@"
}
# R 4.3.3 lm(y ~ splines::bs(x,df=6)), predict.lm confidence and prediction intervals.
replay -c "CREATE TEMP TABLE saved AS FROM '$out/model.parquet';
CREATE TEMP TABLE grid AS FROM ml_stat_bs_basis('x',(SELECT knots FROM saved),[-7,-2.984375,0,1,5,13,18]);
CREATE TEMP TABLE scores AS FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),
 (SELECT names FROM grid),(SELECT features FROM grid));
SELECT IF(count(*)=7 AND countif(len(features[rid])=6 AND list_count(features[rid])=6 AND
 list_max(list_transform(range(1,7),lambda j:abs(features[rid][j]-expected[j])))<1e-9)=7,
 'Basis OK',error('basis mismatch')) FROM grid CROSS JOIN (VALUES
(1,[-107.333575583864,24.9760604796993,-1.40547742225565,0,0,0]),
(2,[0,0,0,0,0,0]),
(3,[0.0361531549493219,0.58874814539121,0.358958430254646,0.0161402694048226,0,0]),
(4,[0.000311322417401029,0.386128797246866,0.552835167420278,0.0607247129154553,0,0]),
(5,[0,0.00467420247817086,0.421718507607032,0.496567476164279,0.0770398137505182,0]),
(6,[0,0,0,0,0,1]),
(7,[0,0,-0.105637700817182,1.40654338011341,-5.51792301926648,5.21701733997025])) expected_rows(rid,expected);
SELECT IF(count(*)=7 AND countif(abs(fit-a)<1e-8 AND abs(conf_low-b)<1e-8 AND abs(conf_high-c)<1e-8
 AND abs(pred_low-d)<1e-8 AND abs(pred_high-e)<1e-8)=7
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded)
 AND (SELECT knots FROM saved)=[-2.984375,-1.80078125,1.2578125,6.19140625,13],
 'Cubic B-spline OK',error('B-spline replay')) FROM scores FULL JOIN (VALUES
(1,85.0750303332119,-107.353382787922,277.503443454346,-107.358514613274,277.508575279698),
(2,-0.083936229372989,-1.01254037458876,0.844667915842784,-1.76837976114474,1.60050730239876),
(3,0.902601908500075,0.349427225256998,1.45577659174315,-0.60771149718659,2.41291531418674),
(4,1.53827775536282,1.00567751466005,2.0708779960656,0.0353781014895411,3.0411774092361),
(5,2.70655539679973,2.13079996835411,3.28231082524534,1.1878261034099,4.22528469018956),
(6,5.3569919548708,4.09617699586623,6.61780691387537,3.46895098231076,7.24503292743084),
(7,6.00856719149336,-10.7067094515522,22.7238438345389,-10.7656844343396,22.7828188173263)) ref(row_id,a,b,c,d,e) USING(row_id);"
reject() {
 if replay -c "$2" >"$out/error" 2>&1; then exit 1; fi
 grep -F "$1" "$out/error" >/dev/null || { cat "$out/error"; exit 1; }
}
reject 'bs: require distinct' 'FROM ml_stat_bs_knots([1,1,1,1,1,2,3,4,5],4)'
reject 'bs: integer' 'FROM ml_stat_bs_knots([1,2,3,4,5],3.5)'
reject 'design: invalid dictionary' "CREATE TEMP TABLE saved AS FROM '$out/model.parquet';
CREATE TEMP TABLE grid AS FROM ml_stat_bs_basis('x',(SELECT list_transform(knots,lambda x:x+1) FROM saved),[-7,-2.984375,0,1,5,13,18]);
CREATE TEMP TABLE scores AS FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),
 (SELECT names FROM grid),(SELECT features FROM grid));"
replay -c "SELECT IF(features=[[0,0,0],[0.375,0.375,0.125],[0,0,1]] AND
 (SELECT knots FROM ml_stat_bs_knots([1,NULL,2,3,4]))=[1,4] AND
 (SELECT features FROM ml_stat_bs_basis('x',[0,1,2,3],[NULL]))=[[NULL,NULL,NULL,NULL,NULL]],
 'Boundary OK',error('boundary')) FROM ml_stat_bs_basis('x',[0,1],[0,0.5,1]);"
reject 'bs: expected increasing' "FROM ml_stat_bs_basis('x',[1,1],[1])"
reject 'bs: nonfinite' "FROM ml_stat_bs_basis('x',[0,1],['Inf'::DOUBLE])"
replay -c "SELECT IF(range(1,4)=[1,2,3] AND
 (SELECT knots FROM ml_stat_bs_knots(range(1,10),6))=[1,3,5,7,9] AND
 (SELECT len(features[1]) FROM ml_stat_bs_basis('x',[1,3,5,7,9],[2]))=6,
 'Cubic dimensions OK',error('cubic dimensions'));"
