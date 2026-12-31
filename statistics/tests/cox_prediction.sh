#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
mkdir -p artifacts
out=$(mktemp -d artifacts/cox.XXXXXXXX)
"$cli" ${agent_flag:-} -bail -list -init /dev/null -unsigned -cmd "LOAD '$ML_EXTENSION'" \
 -cmd '.read methods/cox_fit.sql' -cmd '.read methods/cox_score.sql' -cmd '.read tests/cox_prediction.sql' \
 -c "COPY (SELECT model FROM fitted) TO '$out/model.parquet' (FORMAT PARQUET);
     COPY predictions TO '$out/reference.parquet' (FORMAT PARQUET);
     COPY (SELECT model FROM ef) TO '$out/ef.parquet' (FORMAT PARQUET);
     COPY ef_scores TO '$out/ef_scores.parquet' (FORMAT PARQUET);"
# Score in a separate CLI process with standard signature checks and no ml extension.
replay() {
 "$cli" ${agent_flag:-} -bail -list -init /dev/null -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet;' \
  -cmd '.read methods/cox_score.sql' -cmd "CREATE TEMP VIEW saved_fit AS SELECT model FROM read_parquet('$out/model.parquet');" -c "$1"
}
replay "CREATE TEMP TABLE actual AS SELECT * FROM ml_stat_score_cox((SELECT model FROM saved_fit),
 ['a','b'],[[0,0],[-1,1],[2,1],[1,0]],[1,15]);
 SELECT CASE WHEN NOT EXISTS (SELECT 1 FROM duckdb_extensions() WHERE extension_name='ml' AND loaded)
 AND (SELECT count(*) FROM actual)=8 AND NOT EXISTS (FROM actual EXCEPT ALL FROM read_parquet('$out/reference.parquet'))
 THEN 'Cox reload OK' ELSE error('prediction mismatch') END AS result;"
replay "CREATE TEMP TABLE actual AS FROM ml_stat_score_cox((SELECT model FROM read_parquet('$out/ef.parquet')),
 ['a','b'],[[0,0],[-1,1],[2,1],[1,0]],range(1,16));
 SELECT IF(NOT EXISTS (SELECT 1 FROM duckdb_extensions() WHERE extension_name='ml' AND loaded)
 AND (SELECT count(*) FROM actual)=60 AND (SELECT count(*) FROM read_parquet('$out/ef_scores.parquet'))=60
 AND NOT EXISTS (FROM actual EXCEPT ALL FROM read_parquet('$out/ef_scores.parquet')),
 'Efron reload OK',error('Efron replay mismatch')) AS result;"
for method in NULL "'exact'"; do
 if "$cli" ${agent_flag:-} -bail -init /dev/null -unsigned -cmd "LOAD '$ML_EXTENSION'" \
  -cmd '.read methods/cox_fit.sql' -c "FROM ml_stat_fit_cox(['x'],[1,1,1,1,3,3],[1,1,1,0,0,0],[[1],[1],[0],[0],[1],[0]],ties:=$method)" >"$out/error.log" 2>&1; then
  printf 'Unexpected tie method %s\n' "$method" >&2; exit 1
 fi
 grep -q 'fit_cox: ties must' "$out/error.log" || { cat "$out/error.log" >&2; exit 1; }
done
for args in "model,['b','a'],[[0,1]],[1]" "model,['a','b'],[[0]],[1]" \
 "model,['a','b'],[[0,NULL]],[1]" "model,['a','b'],[[0,1]],[-1]" \
 "model,['a','b'],[[0,1]],[1,1]" "model,['a','b'],[[0,1]],[]" \
 "struct_update(model,kind:='invalid'),['a','b'],[[0,1]],[1]" \
 "struct_update(model,baseline:=list_reverse(model.baseline)),['a','b'],[[0,1]],[1]"; do
 expr=${args%%,\[*}
 rest=${args#*,\[}
 if replay "SELECT count(*) FROM ml_stat_score_cox((SELECT $expr FROM saved_fit),[$rest)" >"$out/error.log" 2>&1; then
  printf 'Unexpected success %s\n' "$args" >&2; exit 1
 fi
 grep -q 'score_cox:' "$out/error.log" || { cat "$out/error.log" >&2; exit 1; }
done
printf 'Cox invalid inputs rejected. Output %s\n' "$out"
