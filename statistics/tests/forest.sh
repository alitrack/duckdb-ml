#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
mkdir -p artifacts
out=$(mktemp -d artifacts/forest.XXXXXXXX)
db() {
 "$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader -unsigned -cmd "LOAD '$ML_EXTENSION'" \
 -cmd '.read methods/subgroup.sql' "$@"
}
db -cmd '.read tests/subgroup.sql' -c "COPY (FROM forest UNION ALL FROM ml_stat_subgroup_forest('gaussian','arm',['A','B'],['A','A','A','A','B','B','B','B'],[1,2,3,4,1,2,3,4],[4,2,3,0,-2,1,0,3]) UNION ALL FROM count_forest) TO '$out/forest.parquet' (FORMAT PARQUET)"
"$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader \
  -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet; LOAD json' \
  -c "SELECT IF(count(*)=21 AND NOT EXISTS (FROM duckdb_extensions() WHERE loaded AND extension_name='ml'),
  'window.forestRows='||to_json(list(f))::VARCHAR||';',error('forest reload')) FROM read_parquet('$out/forest.parquet') f" > "$out/rows.js"
mkdir "$out/tests" "$out/methods"
cp methods/forest.js "$out/methods/"
# Inject only the fixed synthetic fixture from tests/subgroup.sql.
awk '/<body / {print "<script src=\"../rows.js\"></script>"} {print}' tests/forest.html > "$out/tests/forest.html"
browser=${CHROMIUM_BIN:-chromium}
"$browser" --headless --disable-gpu --dump-dom "file://$PWD/$out/tests/forest.html" > "$out/dom" 2>"$out/browser.log"
grep -q '<body data-result="pass" data-plots="7"' "$out/dom"
for method in logit efron breslow gaussian poisson quasipoisson; do
  awk -v m="$method" '$1==m && NF==2 {print $2}' "$out/dom" | base64 -d > "$out/$method.svg"
  grep -q '<svg xmlns="http://www.w3.org/2000/svg"' "$out/$method.svg"
done
printf 'Forest SVG OK %s\n' "$out"
