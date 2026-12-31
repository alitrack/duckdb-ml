#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
mkdir -p artifacts
out=$(mktemp -d artifacts/poly.XXXXXXXX)
cli() { "${DUCKDB_BIN:-duckdb}" -bail -init /dev/null -list -noheader "$@"; }
cli -unsigned -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' -c "
CREATE TEMP TABLE data0 AS SELECT list(x ORDER BY i) AS xs,list(1+x/3+sin(x)+cos(i)/4 ORDER BY i) AS y
 FROM (SELECT i,i*i/64.0-3 AS x FROM range(1,33) t(i));
CREATE TEMP TABLE params AS FROM ml_stat_poly_fit((SELECT xs FROM data0),4);
CREATE TEMP TABLE basis AS FROM ml_stat_poly_basis('x',(SELECT spec FROM params),(SELECT xs FROM data0));
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_ols((SELECT names FROM basis),(SELECT levels FROM basis),
 (SELECT features FROM basis),(SELECT y FROM data0));
COPY (SELECT spec,dictionary,model FROM params CROSS JOIN fitted) TO '$out/model.parquet' (FORMAT PARQUET);"
replay() {
 cli -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet;' \
     -cmd '.read core.sql' "$@"
}
# R 4.3.3 stats::poly and predict.lm on the same rows, degree 4.
replay -c "CREATE TEMP TABLE saved AS FROM '$out/model.parquet';
CREATE TEMP TABLE grid AS FROM ml_stat_poly_basis('x',(SELECT spec FROM saved),[-4,-2.984375,0,1,5,13,14]);
CREATE TEMP TABLE scores AS FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),
 (SELECT names FROM grid),(SELECT features FROM grid));
SELECT IF(count(*)=7 AND countif(len(features[rid])=4 AND list_count(features[rid])=4 AND
 list_max(list_transform(range(1,5),lambda j:abs(features[rid][j]-expected[j])))<1e-10)=7,
 'Polynomial basis OK',error('basis mismatch')) FROM grid CROSS JOIN (VALUES
(1,[-0.237251363208133,0.337157045319706,-0.519329274931833,0.830623092228305]),
(2,[-0.200664557493949,0.204858720102346,-0.207654714142407,0.209772044650238]),
(3,[-0.0931556360876535,-0.0815945653511028,0.199912100560084,-0.172824189799467]),
(4,[-0.0571317043075337,-0.143434193756756,0.208168383431143,-0.069970694758178]),
(5,[0.0869640228129454,-0.219399610331172,-0.0715327192519759,0.225499565371176]),
(6,[0.375155477053904,0.451356422351337,0.457509886271408,0.414709485549731]),
(7,[0.411179408834024,0.612327820108338,0.868450419378945,1.24659322747912])) ref(rid,expected);
SELECT IF(count(*)=7 AND countif(abs(fit-a)<1e-8 AND abs(conf_low-b)<1e-8 AND abs(conf_high-c)<1e-8
 AND abs(pred_low-d)<1e-8 AND abs(pred_high-e)<1e-8)=7
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'Polynomial replay OK',error('interval mismatch')) FROM scores FULL JOIN (VALUES
(1,-0.841523480045325,-2.38237184390621,0.699324883815562,-2.94377220790994,1.26072524781929),
(2,-0.55989783453467,-1.20043746541531,0.0806417963459742,-2.12690997619929,1.00711430712995),
(3,0.804828167514983,0.316869451785127,1.29278688324484,-0.706244213826284,2.31590054885625),
(4,1.30341025486834,0.843727304039421,1.76309320569725,-0.198769644038055,2.80559015377473),
(5,2.87259389181144,2.33194911246581,3.41323867115706,1.34369467641844,4.40149310720443),
(6,5.60387274367931,4.35957724058689,6.84816824677172,3.70821788785464,7.49952759950398),
(7,6.6002399948817,4.17179072700486,9.02868926275853,3.78197778563871,9.41850220412469)) ref(row_id,a,b,c,d,e) USING(row_id);
SELECT IF(features[1]=[NULL,NULL,NULL] AND len(features)=3 AND features[2]=features[3]
 AND abs(features[2][3]+0.1647653606035704)<1e-10,'Ties OK',error('ties or NULL'))
 FROM ml_stat_poly_basis('x',(SELECT spec FROM ml_stat_poly_fit([3,1,1,8,10,4],3)),[NULL,1,1]);"
reject() {
 if replay -c "$2" >"$out/error" 2>&1; then exit 1; fi
 grep -F "$1" "$out/error" >/dev/null || { cat "$out/error"; exit 1; }
}
reject 'poly: positive integer' 'FROM ml_stat_poly_fit([1,1,2],2)'
reject 'poly: positive integer' 'FROM ml_stat_poly_fit([1,2,3],1.5)'
reject 'poly: expected finite' 'FROM ml_stat_poly_fit([1,2,NULL],1)'
reject 'poly: invalid specification' "FROM ml_stat_poly_basis('x',(SELECT struct_update(spec,beta:=[1,1,0,1]) FROM '$out/model.parquet'),[2]);"
reject 'design: invalid dictionary' "CREATE TEMP TABLE saved AS FROM '$out/model.parquet';
CREATE TEMP TABLE grid AS FROM ml_stat_poly_basis('x',(SELECT struct_update(spec,origin:=spec.origin+1) FROM saved),[-4,-2.984375,0,1,5,13,14]);
CREATE TEMP TABLE scores AS FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),
 (SELECT names FROM grid),(SELECT features FROM grid));"
