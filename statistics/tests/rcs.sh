#!/bin/sh
set -eu
: "${ML_EXTENSION:?Set ML_EXTENSION to an absolute path to a trusted ml build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
cli=${DUCKDB_BIN:-duckdb}
agent_flag=
case "$("$cli" --version 2>/dev/null)" in v2.*) agent_flag=-no-agent;; esac
cd "$(dirname "$0")/.."
mkdir -p artifacts
out=$(mktemp -d artifacts/rcs.XXXXXXXX)
"$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader -unsigned -cmd "LOAD '$ML_EXTENSION'" \
 -cmd '.read methods/rcs.sql' -cmd '.read methods/design.sql' -cmd '.read methods/ols_fit.sql' -cmd '.read tests/rcs.sql' \
 -c "COPY (SELECT variable,knots,dictionary,model FROM basis CROSS JOIN fitted) TO '$out/bundle.parquet' (FORMAT PARQUET)"
replay() {
 "$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader \
 -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet;' \
 -cmd '.read methods/rcs.sql' -cmd '.read methods/design.sql' -cmd '.read methods/ols_score.sql' \
 -cmd "CREATE TEMP TABLE saved AS FROM read_parquet('$out/bundle.parquet')" "$@"
}
replay -c "CREATE TEMP TABLE fresh AS FROM ml_stat_rcs_basis((SELECT variable FROM saved),
 (SELECT knots FROM saved),[-8,-4,NULL,0,2.5,4.5,8]);
CREATE TEMP TABLE scores AS FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),
 (SELECT names FROM fresh),(SELECT features FROM fresh));
SELECT IF(count(*)=6 AND countif(abs(fit-a)<1e-8 AND abs(conf_low-b)<1e-8
 AND abs(conf_high-c)<1e-8 AND abs(pred_low-d)<1e-8 AND abs(pred_high-e)<1e-8)=6
 AND NOT EXISTS (FROM duckdb_extensions() WHERE loaded AND extension_name='ml'),
 'Intervals OK',error('spline interval mismatch')) FROM scores FULL JOIN (VALUES
 (1,6.35930426459646,5.61146195842498,7.10714657076795,4.79790782843198,7.92070070076094),
 (2,3.61881624603521,3.40558115850575,3.83205133356467,2.2316753308716,5.00595716119882),
 (4,4.27890126589666,3.95070460532726,4.60709792646607,2.86950289638712,5.68829963540621),
 (5,7.75712089960747,7.46486080089034,8.04938099832459,6.35565499518118,9.15858680403375),
 (6,12.8606408295132,12.6228713440742,13.0984103149523,11.469517167083,14.2517644919434),
 (7,22.5548395212402,21.7113919522806,23.3982870901998,20.9454624623907,24.1642165800897)) ref(row_id,a,b,c,d,e) USING(row_id);"
reject() {
 expected=$1
 shift
 if "$@" >"$out/error" 2>&1; then exit 1; fi
 grep -F "$expected" "$out/error" >/dev/null || { cat "$out/error"; exit 1; }
}
for k in '[1,2]' '[1,1,2]' '[1,3,2]' '[1,NULL,3]' '[1,2,1e999]'; do
 reject 'finite knots' replay -c "FROM ml_stat_rcs_basis('dose',$k,[0])"
done
reject 'nonfinite data' replay -c "FROM ml_stat_rcs_basis('dose',[1,2,3],[1e999])"
reject 'invalid dictionary' replay -c "UPDATE saved SET knots=[-4,-1,0,2,4.5];
CREATE TEMP TABLE fresh AS FROM ml_stat_rcs_basis((SELECT variable FROM saved),
 (SELECT knots FROM saved),[-8,-4,NULL,0,2.5,4.5,8]);
CREATE TEMP TABLE scores AS FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),
 (SELECT names FROM fresh),(SELECT features FROM fresh));
"
printf '%s\n' 'RCS checks OK'
