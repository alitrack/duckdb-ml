#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
mkdir -p artifacts
out=$(mktemp -d artifacts/ols.XXXXXXXX)
"$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader -unsigned -cmd "LOAD '$ML_EXTENSION'" \
 -cmd '.read methods/design.sql' -cmd '.read methods/ols_fit.sql' -cmd '.read tests/ols_design.sql' \
 -c "COPY (SELECT dictionary,model FROM fullfit) TO '$out/bundle.parquet' (FORMAT PARQUET)"
replay() {
 "$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader \
 -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet;' \
 -cmd '.read methods/design.sql' -cmd '.read methods/ols_score.sql' \
 -cmd "CREATE TEMP TABLE saved AS FROM read_parquet('$out/bundle.parquet')" "$@"
}
replay -c "CREATE TEMP TABLE scores AS FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),['x','g','h'],[[1,3,1],[NULL,1,5],[0,2,4],[-1,3,4]]);
SELECT IF(count(*)=3 AND countif(abs(fit-a)<1e-8 AND abs(conf_low-b)<1e-8 AND abs(conf_high-c)<1e-8
 AND abs(pred_low-d)<1e-8 AND abs(pred_high-e)<1e-8)=3
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'Replay OK',error('interval mismatch')) FROM scores FULL JOIN (VALUES
 (1,16.1360390560353,14.7941372793246,17.4779408327459,9.96669440277814,22.3053837092924),
 (3,14.5939862101029,13.3095436968933,15.8784287233125,8.4368841610807,20.7510882591251),
 (4,12.8709927284702,11.4975820884982,14.2444033684422,6.69471797273581,19.0472674842045)) gold(row_id,a,b,c,d,e) USING(row_id);"
reject() {
 expected=$1
 shift
 if "$@" >"$out/error" 2>&1; then exit 1; fi
 grep -F "$expected" "$out/error" >/dev/null || { cat "$out/error"; exit 1; }
}
train() {
 "$cli" ${agent_flag:-} -bail -init /dev/null -unsigned -cmd "LOAD '$ML_EXTENSION'" \
 -cmd '.read methods/design.sql' -cmd '.read methods/ols_fit.sql' -c "FROM ml_stat_fit_ols(['x'],[[]],[[0],[0],[1],[1]],$1)"
}
reject 'outcome length' train '[0,1]'
reject 'finite outcomes' train '[0,1,NULL,1]'
reject 'finite outcomes' train '[0,1,1e999,1]'
reject 'perfect' train '[0,0,1,1]'
reject 'unknown level' replay -c "FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),['x','g','h'],[[1,9,4]])"
reject 'invalid model' replay -c "FROM ml_stat_score_ols((SELECT struct_update(model,columns:=list_reverse(model.columns)) FROM saved),(SELECT dictionary FROM saved),['x','g','h'],[[1,3,4]])"
reject 'invalid model' replay -c "FROM ml_stat_score_ols((SELECT struct_update(model,geometry:=struct_update(model.geometry,factors:=[0.0])) FROM saved),(SELECT dictionary FROM saved),['x','g','h'],[[1,3,4]])"
reject 'invalid model' replay -c "FROM ml_stat_score_ols((SELECT struct_update(model,critical:=-1.0) FROM saved),(SELECT dictionary FROM saved),['x','g','h'],[[1,3,4]])"
printf '%s\n' 'OLS checks OK'
