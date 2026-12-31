#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
mkdir -p artifacts
out=$(mktemp -d artifacts/fg.XXXXXXXX)
fit_fg() {
 "$cli" ${agent_flag:-} -bail -noheader -list -init /dev/null -unsigned -cmd "LOAD '$ML_EXTENSION'" \
  -cmd '.read methods/fine_gray.sql' -cmd '.read methods/fine_gray_score.sql' "$@"
}
fit_fg -cmd '.read tests/fine_gray_prediction.sql' -c "COPY (SELECT model FROM trained) TO '$out/model.parquet'; COPY original TO '$out/ref.parquet';"
score_fg() {
 "$cli" ${agent_flag:-} -bail -noheader -list -init /dev/null \
  -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false;' \
  -cmd '.read methods/fine_gray_score.sql' -cmd "CREATE TEMP TABLE trained AS FROM read_parquet('$out/model.parquet');" "$@"
}
score_fg -c "CREATE TEMP TABLE replay AS FROM ml_stat_score_fine_gray((SELECT model FROM trained),['x0','x1'],[[0,0],[1,-1]]);
 SELECT CASE WHEN NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded)
 AND (SELECT count(*) FROM replay)=8 AND NOT EXISTS (
 (FROM replay EXCEPT ALL FROM read_parquet('$out/ref.parquet')) UNION ALL
 (FROM read_parquet('$out/ref.parquet') EXCEPT ALL FROM replay))
 THEN 'Standalone Fine-Gray replay OK' ELSE error('replay mismatch') END;"
reject_fg() {
 if score_fg -c "FROM ml_stat_score_fine_gray((SELECT $1 FROM trained),$2)" >"$out/log" 2>&1; then exit 1; fi
 grep -Fq 'score_fine_gray: invalid' "$out/log" || { cat "$out/log" >&2; exit 1; }
}
args="['x0','x1'],[[0,0]]"
reject_fg model "['x1','x0'],[[0,0]]"
reject_fg model "['x0','x1'],[[0]]"
reject_fg model "['x0','x1'],[[0,NULL]]"
reject_fg model "$args,[-1]"
reject_fg model "$args,[1,1]"
reject_fg "struct_update(model,kind:='wrong')" "$args"
reject_fg "struct_update(model,times:=[1.,3.,2.,5.])" "$args"
reject_fg "struct_update(model,hazard:=[0.1,0.3,0.2,0.4])" "$args"
reject_fg "struct_update(model,followup:=4)" "$args"
printf '%s\n' 'Fine-Gray score rejection checks OK'
