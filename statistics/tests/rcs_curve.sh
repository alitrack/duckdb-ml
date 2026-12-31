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
 -cmd '.read methods/rcs.sql' -cmd '.read methods/rcs_knots.sql' -cmd '.read methods/rcs_fit.sql' -cmd '.read tests/rcs_curve.sql' \
 -c "COPY (SELECT model,knots FROM fitted) TO '$out/bundle.parquet' (FORMAT PARQUET)"
replay() {
 "$cli" ${agent_flag:-} -bail -init /dev/null -list -noheader \
 -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet;' \
 -cmd '.read methods/rcs.sql' -cmd '.read methods/rcs_knots.sql' -cmd '.read methods/rcs_curve.sql' \
 -cmd "CREATE TEMP TABLE saved AS FROM read_parquet('$out/bundle.parquet')" "$@"
}
replay -c "CREATE TEMP TABLE result AS FROM ml_stat_rcs_curve((SELECT model FROM saved WHERE model.method='logit'),(SELECT knots FROM saved WHERE model.method='logit'),1.25,[-10,0,1.25,10]);
SELECT IF(count(*)=4 AND countif(abs(ratio-a)<1e-8 AND abs(lower95-b)<1e-8 AND abs(upper95-c)<1e-8
 AND measure='OR')=4 AND NOT EXISTS (FROM duckdb_extensions() WHERE loaded AND extension_name='ml'),
 'Replay OK',error('curve mismatch')) FROM result FULL JOIN (VALUES
 (-10,15.4962175131487,4.01377479212448,59.8271626215766),
 (0,0.961799139449486,0.78641835312251,1.17629195831047),
 (1.25,1,1,1),
 (10,12.5167947609023,2.92129480238424,53.6303802542229)) gold(exposure,a,b,c) USING(exposure);"
replay -c "CREATE TEMP TABLE result AS FROM ml_stat_rcs_curve((SELECT model FROM saved WHERE model.method='efron'),(SELECT knots FROM saved WHERE model.method='efron'),1.25,[-10,0,1.25,10]);
SELECT IF(count(*)=4 AND countif(abs(ratio-a)<1e-8 AND abs(lower95-b)<1e-8 AND abs(upper95-c)<1e-8
 AND measure='HR')=4 AND NOT EXISTS (FROM duckdb_extensions() WHERE loaded AND extension_name='ml'),
 'Replay OK',error('curve mismatch')) FROM result FULL JOIN (VALUES
 (-10,0.0914829772397714,0.0448503014132062,0.186601535796775),
 (0,1.1239566642864,1.0057396140178,1.25606923063036),
 (1.25,1,1,1),
 (10,0.1217834310462,0.0572567449150339,0.259029815603269)) gold(exposure,a,b,c) USING(exposure);"
replay -c "CREATE TEMP TABLE result AS FROM ml_stat_rcs_curve((SELECT model FROM saved WHERE model.method='breslow'),(SELECT knots FROM saved WHERE model.method='breslow'),1.25,[-10,0,1.25,10]);
SELECT IF(count(*)=4 AND countif(abs(ratio-a)<1e-8 AND abs(lower95-b)<1e-8 AND abs(upper95-c)<1e-8
 AND measure='HR')=4 AND NOT EXISTS (FROM duckdb_extensions() WHERE loaded AND extension_name='ml'),
 'Replay OK',error('curve mismatch')) FROM result FULL JOIN (VALUES
 (-10,0.0994608076532315,0.0489548898697389,0.202072812038906),
 (0,1.12261777694731,1.00466157685101,1.25442308351066),
 (1.25,1,1,1),
 (10,0.133630485043734,0.0631649559459636,0.28270591288467)) gold(exposure,a,b,c) USING(exposure);"
reject() {
 expected=$1
 shift
 if "$@" >"$out/error" 2>&1; then exit 1; fi
 grep -F "$expected" "$out/error" >/dev/null || { cat "$out/error"; exit 1; }
}
reject 'invalid model' replay -c "UPDATE saved SET knots=[-8,-4,0,4,8]; FROM ml_stat_rcs_curve((SELECT model FROM saved WHERE model.method='logit'),(SELECT knots FROM saved WHERE model.method='logit'),1.25,[1])"
reject 'invalid model' replay -c "FROM ml_stat_rcs_curve((SELECT model FROM saved WHERE model.method='efron'),(SELECT knots FROM saved WHERE model.method='efron'),1.25,[NULL])"
reject 'invalid model' replay -c "UPDATE saved SET model=struct_update(model,cov:=[[0.0]]); FROM ml_stat_rcs_curve((SELECT model FROM saved WHERE model.method='breslow'),(SELECT knots FROM saved WHERE model.method='breslow'),1.25,[1])"
reject '3..9' replay -c 'FROM ml_stat_rcs_knots(range(100),2)'
reject 'distinct knots' replay -c 'FROM ml_stat_rcs_knots([1,1,2,2,3,3],3)'
