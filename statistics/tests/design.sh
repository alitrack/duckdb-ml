#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
mkdir -p artifacts
out=$(mktemp -d artifacts/design.XXXXXXXX)
"$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader -unsigned -cmd "LOAD '$ML_EXTENSION'" \
 -cmd '.read methods/design.sql' -cmd '.read methods/cox_fit.sql' -cmd '.read tests/design.sql' \
 -c "COPY (SELECT dictionary,model FROM train CROSS JOIN fitted) TO '$out/bundle.parquet' (FORMAT PARQUET)"
replay() {
 "$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader \
 -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet;' \
 -cmd '.read methods/design.sql' -cmd '.read methods/cox_score.sql' \
 -cmd "CREATE TEMP TABLE saved AS FROM read_parquet('$out/bundle.parquet')" "$@"
}
replay < tests/design_replay.sql
reject() {
 if replay -c "FROM $1" >"$out/error.log" 2>&1; then exit 1; fi
 grep -Fq "design: $2" "$out/error.log" || { cat "$out/error.log" >&2; exit 1; }
}
saved='(SELECT dictionary FROM saved)'
reject "ml_stat_apply_design($saved,['x','h','g'],[[1,1,1]])" 'invalid dictionary'
reject "ml_stat_apply_design($saved,['x','g','h'],[[NULL,9,1],[1,1,1]])" 'unknown level'
reject "ml_stat_apply_design(struct_update($saved,kind:='v2'),['x','g','h'],[[1,1,1]])" 'invalid dictionary'
reject "ml_stat_fit_design(['x','x'],[[],[]],[[1,2]])" 'invalid dictionary'
reject "ml_stat_fit_design(['x'],[['a','a']],[['a']])" 'invalid levels'
reject "ml_stat_fit_design(['x'],[['a','b']],[['a']])" 'unobserved training level'
reject "ml_stat_fit_design(['x'],[[]],[[1,2]])" 'invalid rows'
reject "ml_stat_fit_design(['x'],[[]],[[NULL]])" 'no complete rows'
reject "ml_stat_fit_design(['x'],[[]],[['NaN']])" 'invalid numeric'
reject "ml_stat_fit_design(['x','y'],[[],[]],[[1,2]],[['x','y'],['y','x']])" 'invalid interaction'
reject "ml_stat_fit_design(['x','y'],[[],[]],[[1e300,1e300]],[['x','y']])" 'invalid product'
printf 'Design checks OK\n'
