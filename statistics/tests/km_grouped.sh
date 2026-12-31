#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
mkdir -p artifacts
out=$(mktemp -d artifacts/km-grouped.XXXXXXXX)
run_fit() {
  "$cli" ${agent_flag:-} -bail -list -init /dev/null -unsigned -cmd "LOAD '$ML_EXTENSION'" -cmd '.read methods/km_grouped.sql' "$@"
}
run_fit -cmd '.read tests/km_grouped.sql' -c "COPY curves TO '$out/curves.parquet' (FORMAT PARQUET);"
# New process with no ml extension loaded.
"$cli" ${agent_flag:-} -bail -list -init /dev/null -c "SELECT CASE WHEN list(risk ORDER BY arm,t)=[4,4,2,1,0,2,1,1,0,0]
  THEN 'KM risk reload OK' ELSE error('risk mismatch') END AS result FROM read_parquet('$out/curves.parquet') WHERE requested;"
for args in "[],[],[],[0]" "['a'],[1,2],[1],[0]" "[NULL],[1],[1],[0]" "[' '],[1],[0],[0]" \
 "['a'],[-1],[1],[0]" "['a'],[NULL],[1],[0]" "['a'],[1],[0.5],[0]" "['a'],[1],[NULL],[0]" \
 "['a'],[1],[1],[]" "['a'],[1],[1],[1,1]" "['a'],[1],[1],[NULL]" "['a'],[1],[1],['Inf']"; do
  if run_fit -c "SELECT count(*) FROM ml_stat_km_grouped($args)" >"$out/error.log" 2>&1; then
    printf 'unexpected success %s\n' "$args" >&2; exit 1
  fi
  grep -q 'km_grouped:' "$out/error.log" || { cat "$out/error.log" >&2; exit 1; }
done
printf 'KM invalid inputs rejected. Output %s\n' "$out"
