#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
mkdir -p artifacts
out=$(mktemp -d artifacts/ns.XXXXXXXX)
cli() { "${DUCKDB_BIN:-duckdb}" -bail -init /dev/null -list -noheader "$@"; }
cli -unsigned -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' -c "
CREATE TEMP TABLE data0 AS SELECT list(x ORDER BY i) AS xs,list(1+x/3+sin(x)+cos(i)/4 ORDER BY i) AS y
 FROM (SELECT i,i*i/64.0-3 AS x FROM range(1,33) t(i));
CREATE TEMP TABLE spec AS FROM ml_stat_ns_knots((SELECT xs FROM data0),4);
CREATE TEMP TABLE basis AS FROM ml_stat_rcs_basis('x',(SELECT knots FROM spec),(SELECT xs FROM data0));
CREATE TEMP TABLE fitted AS FROM ml_stat_fit_ols((SELECT names FROM basis),(SELECT levels FROM basis),
 (SELECT features FROM basis),(SELECT y FROM data0));
COPY (SELECT knots,dictionary,model FROM spec CROSS JOIN fitted) TO '$out/model.parquet' (FORMAT PARQUET);"
replay() {
 cli -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet;' \
     -cmd '.read core.sql' "$@"
}
# R 4.3.3 lm(y ~ splines::ns(x,df=4)), predict.lm confidence and prediction intervals.
replay -c "CREATE TEMP TABLE saved AS FROM '$out/model.parquet';
CREATE TEMP TABLE grid AS FROM ml_stat_rcs_basis('x',(SELECT knots FROM saved),[-7,-2.984375,0,1,5,13,18]);
CREATE TEMP TABLE scores AS FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),
 (SELECT names FROM grid),(SELECT features FROM grid));
SELECT IF(count(*)=7 AND countif(abs(fit-a)<1e-8 AND abs(conf_low-b)<1e-8 AND abs(conf_high-c)<1e-8
 AND abs(pred_low-d)<1e-8 AND abs(pred_high-e)<1e-8)=7
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded)
 AND (SELECT knots FROM saved)=[-2.984375,-1.80078125,1.2578125,6.19140625,13],
 'Natural spline OK',error('natural spline replay')) FROM scores FULL JOIN (VALUES
(1,-0.49109586661031,-4.0787438846964,3.09655215147578,-4.33329883071576,3.35110709749514),
(2,-0.398846695530723,-1.04582669008245,0.248133299021006,-1.91867840629801,1.12098501523657),
(3,0.770037030154402,0.296382606067215,1.24369145424159,-0.684491700796291,2.22456576110509),
(4,1.4878178079837,1.00378597203742,1.97184964392999,0.0298767481622875,2.94575886780512),
(5,2.76293219884304,2.29686847489335,3.22899592279272,1.31085757593776,4.21500682174832),
(6,5.46386312542582,4.50940361617023,6.41832263468142,3.78985647355371,7.13786977729794),
(7,7.75636965533467,5.39922888886632,10.113510421803,5.02737388607253,10.4853654245968)) ref(row_id,a,b,c,d,e) USING(row_id);"
reject() {
 if replay -c "$2" >"$out/error" 2>&1; then exit 1; fi
 grep -F "$1" "$out/error" >/dev/null || { cat "$out/error"; exit 1; }
}
reject 'ns: require distinct' 'FROM ml_stat_ns_knots([1,1,1,1,2,3,4],3)'
reject 'ns: integer' 'FROM ml_stat_ns_knots([1,2,3,4],2.5)'
reject 'design: invalid dictionary' "CREATE TEMP TABLE saved AS FROM '$out/model.parquet';
CREATE TEMP TABLE grid AS FROM ml_stat_rcs_basis('x',(SELECT list_transform(knots,lambda x:x+1) FROM saved),[-7,-2.984375,0,1,5,13,18]);
CREATE TEMP TABLE scores AS FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),
 (SELECT names FROM grid),(SELECT features FROM grid));"
