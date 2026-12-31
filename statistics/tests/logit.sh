#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
mkdir -p artifacts
out=$(mktemp -d artifacts/logit.XXXXXXXX)
"$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader -unsigned -cmd "LOAD '$ML_EXTENSION'" \
 -cmd '.read methods/design.sql' -cmd '.read methods/logit_fit.sql' -cmd '.read tests/logit.sql' \
 -c "COPY (SELECT dictionary,model FROM fullfit) TO '$out/bundle.parquet' (FORMAT PARQUET)"
replay() {
 "$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader \
 -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet;' \
 -cmd '.read methods/design.sql' -cmd '.read methods/logit_score.sql' \
 -cmd "CREATE TEMP TABLE saved AS FROM read_parquet('$out/bundle.parquet')" "$@"
}
replay -c "CREATE TEMP TABLE scores AS FROM ml_stat_score_logit((SELECT model FROM saved),(SELECT dictionary FROM saved),['x','g','h'],[[1,3,1],[NULL,1,5],[0,2,4],[-1,3,4]]);
SELECT IF(list(row_id ORDER BY row_id)=[1,3,4] AND count(probability)=3
 AND max(abs(probability-CASE row_id WHEN 1 THEN .604216377434252 WHEN 3 THEN .541436638344132 ELSE .367763302213465 END))<1e-9
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'Replay OK',error('probability mismatch')) FROM scores;"
reject() {
 expected=$1
 shift
 if "$@" >"$out/error" 2>&1; then exit 1; fi
 grep -F "$expected" "$out/error" >/dev/null || { cat "$out/error"; exit 1; }
}
train() {
 "$cli" ${agent_flag:-} -bail -init /dev/null -unsigned -cmd "LOAD '$ML_EXTENSION'" \
 -cmd '.read methods/design.sql' -cmd '.read methods/logit_fit.sql' -c "FROM ml_stat_fit_logit(['x'],[[]],[[0],[0],[1],[1]],$1)"
}
reject 'outcome length' train '[0,1]'
reject 'binary outcomes' train '[0,1,NULL,1]'
reject 'binary outcomes' train '[0,1,2,1]'
reject 'separation' train '[0,0,1,1]'
reject 'unknown level' replay -c "FROM ml_stat_score_logit((SELECT model FROM saved),(SELECT dictionary FROM saved),['x','g','h'],[[1,9,4]])"
reject 'invalid model' replay -c "FROM ml_stat_score_logit((SELECT struct_update(model,columns:=list_reverse(model.columns)) FROM saved),(SELECT dictionary FROM saved),['x','g','h'],[[1,3,4]])"
printf '%s\n' 'Logit checks OK'
