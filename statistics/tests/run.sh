#!/bin/sh
set -eu
# Supported engines are 1.5.6 and 2.x (nothing older). Override with DUCKDB=/path/to/duckdb.
# The 2.x-only -no-agent flag is omitted: 1.5.6 has no agent, and 2.x's agent
# activates only with AI_AGENT set, which this script never does.
if [ -n "${DUCKDB:-}" ]; then :
elif command -v duckdb >/dev/null && duckdb --version 2>&1 | grep -q '^v2\.'; then DUCKDB=$(command -v duckdb)
elif command -v duckdb >/dev/null && duckdb --version 2>&1 | grep -q '^v1\.5\.'; then DUCKDB=$(command -v duckdb)
elif command -v duckdb >/dev/null; then echo "error: $(duckdb --version 2>&1 | head -1) is not supported; ml-statistics tests require DuckDB 1.5.6 or 2.x (set DUCKDB=/path/to/duckdb)" >&2; exit 2
else echo "error: no duckdb on PATH; set DUCKDB=/path/to/duckdb (1.5.6 or 2.x)" >&2; exit 2; fi
command -v "$DUCKDB" >/dev/null
echo "engine: $DUCKDB ($($DUCKDB --version 2>&1 | head -1))"
mkdir -p artifacts
out=$(mktemp -d "${TMPDIR:-artifacts}/ml-statistics.XXXXXXXX")
"$DUCKDB" -bail -list -init /dev/null -cmd '.read methods/competing_cif.sql' < tests/competing_cif.sql
"$DUCKDB" -bail -list -init /dev/null -cmd '.read methods/time_roc.sql' < tests/time_roc.sql
time_inference() {
  "$DUCKDB" -bail -list -init /dev/null -cmd '.read methods/time_roc.sql' -cmd '.read methods/time_auc.sql' "$@"
}
time_inference < tests/time_auc.sql
if time_inference -c 'FROM ml_stat_time_auc_ci([1,2],[1,0],[1,0],1.5,1,0.8)' >"$out/ci.log" 2>&1; then exit 1; fi
grep -Fq 'time_auc: use' "$out/ci.log"
if time_inference -c 'FROM ml_stat_compare_time_auc([1,2],[1,0],[1,0],[1],1.5)' >"$out/ci.log" 2>&1; then exit 1; fi
grep -Fq 'ipcw: invalid' "$out/ci.log"
reject_time() {
  if "$DUCKDB" -bail -init /dev/null -cmd '.read methods/time_roc.sql' -c "FROM $1" >"$out/time.log" 2>&1; then exit 1; fi
  grep -Fq "$2" "$out/time.log"
}
for invalid in '[1],[1,2],[0],1' '[1],[1.5],[0],1' '[1],[1],[NULL],1' '[1],[1],[0],2' \
               '[-1],[1],[0],0' '[1],[1],[0],1,0' '[1],[1],[1e999],1' '[],[],[],0'; do
  reject_time "ml_stat_time_roc($invalid)" 'ipcw: invalid'
done
reject_time 'ml_stat_time_brier([1],[1],[1.1],1)' 'expected probabilities'
calibration_sql() {
  "$DUCKDB" -bail -list -init /dev/null -cmd '.read methods/competing_cif.sql' -cmd '.read methods/survival_calibration.sql' "$@"
}
calibration_sql < tests/survival_calibration.sql
for invalid in '[1],[1],[],1' '[1],[0],[1.1],1' '[1],[0],[NULL],1' '[1],[1.2],[0],1' \
               '[1],[1],[0],2' '[1],[1],[0],1,1.5' '[1],[1],[0],1,1001' \
               "[1],[3],[0],1,2,'quantile',1,'complete_case'" "[1],[0],[0],1,2,'quantile',1,'complete_case'"; do
  if calibration_sql -c "FROM ml_stat_survival_calibration($invalid)" >"$out/cal.log" 2>&1; then exit 1; fi
  grep -Fq 'calibration:' "$out/cal.log"
done
dca_sql() {
  "$DUCKDB" -bail -list -init /dev/null -cmd '.read methods/competing_cif.sql' -cmd '.read methods/survival_dca.sql' "$@"
}
dca_sql < tests/survival_dca.sql
for invalid in '[1],[1],[],1,[.5]' '[1],[1],[1.1],1,[.5]' '[1],[1],[1],1,[]' '[1],[1],[1],1,[1]' \
               '[1],[1],[1],1,[.2,.2]' '[1],[1],[1],1,[.3,.1]' '[1],[1],[1],1,[NULL]' \
               "[1],[3],[0],1,[.1],1,'complete_case'" "[1],[0],[0],1,[.1],1,'complete_case'"; do
  if dca_sql -c "FROM ml_stat_survival_dca($invalid)" >"$out/dca.log" 2>&1; then exit 1; fi
  grep -Fq 'dca:' "$out/dca.log"
done
impact_sql() {
  dca_sql -cmd '.read methods/clinical_impact.sql' "$@"
}
impact_sql < tests/clinical_impact.sql
for invalid in '[1],[1],[.2],0' '[1],[1],[.2],1.5' '[1],[1],[.2],NULL' '[2],[.5],[0]' \
               '[NULL],[.5],[0]' '[1],[.5],[1.1]' '[1],[.5],[.3,.3]' '[1],[],[.2]'; do
  if impact_sql -c "FROM ml_stat_binary_cic($invalid)" >"$out/impact.log" 2>&1; then exit 1; fi
  grep -Eq '(dca|cic):' "$out/impact.log"
done
bootstrap_sql() {
  impact_sql -cmd '.read methods/survival_calibration.sql' -cmd '.read methods/bootstrap.sql' -cmd '.read methods/curve_intervals.sql' "$@"
}
bootstrap_sql < tests/bootstrap.sql
for invalid in 'ml_stat_bootstrap_rows(0)' 'ml_stat_bootstrap_rows(2,99)' 'ml_stat_bootstrap_rows(2,100,1.5)' 'ml_stat_bootstrap_rows(100001,100)' \
               'ml_stat_bootstrap_dca([1,2],[0],[.1,.2],1,[.5])' 'ml_stat_bootstrap_calibration([1,2],[1,0],[.1,.2],1,1000,10000)'; do
  if bootstrap_sql -c "FROM $invalid" >"$out/boot.log" 2>&1; then exit 1; fi
  grep -Fq 'bootstrap:' "$out/boot.log"
done
reject_cif() {
  if "$DUCKDB" -bail -list -init /dev/null -cmd '.read methods/competing_cif.sql' -c "FROM ml_stat_cif_points($1)" >"$out/cif.log" 2>&1; then exit 1; fi
  grep -Fq "competing_cif: $2" "$out/cif.log"
}
reject_cif '[1,2],[1],[1]' 'expected equal nonempty arrays'
reject_cif '[1],[0],[1]' 'no observed cause'
reject_cif '[-1],[1],[1]' 'invalid follow-up'
reject_cif '[1],[1.5],[1]' 'invalid event code'
reject_cif '[1],[NULL],[1]' 'invalid event code'
reject_cif '[1],[1],[NULL]' 'invalid group'
cp methods/ols.sql "$out/ols.sql"
cd "$out"
$DUCKDB -bail -list -init /dev/null -cmd '.read ols.sql' -c "COPY (SELECT * FROM ml_stat_fit_simple([1.,2.,3.,4.,5.],[2.,5.,7.,9.,10.])) TO 'model.parquet' (FORMAT PARQUET)"
$DUCKDB -bail -list -init /dev/null -cmd '.read ols.sql' -c "SELECT CASE WHEN count(*)=1 AND bool_and(n=5 AND abs(slope-2)<1e-10 AND abs(intercept-0.6)<1e-10 AND abs(ml_stat_score_simple(kind,intercept,slope,6)-12.6)<1e-10 AND abs(ml_stat_score_simple(kind,intercept,slope,7)-14.6)<1e-10) THEN 'OLS reload OK' ELSE error('OLS mismatch') END AS result FROM 'model.parquet'"
reject() {
  if $DUCKDB -bail -init /dev/null -cmd '.read ols.sql' -c "$1" >failure.log 2>&1; then exit 1; fi
  grep -Fq "$2" failure.log
}
reject 'SELECT n FROM ml_stat_fit_simple([1,1,1],[1,2,3])' 'expected at least'
reject 'SELECT * FROM ml_stat_fit_simple([1,2,3],[1,NULL,3])' 'expected at least'
reject 'SELECT * FROM ml_stat_fit_simple([1,2,3],[1,2])' 'expected at least'
reject "SELECT ml_stat_score_simple('unknown',1,2,3)" 'invalid model'
reject 'SELECT * FROM ml_stat_fit_simple([1.,2.],[1.,2.])' 'expected at least'
reject 'SELECT * FROM ml_stat_fit_simple([1.,2.,1e999],[1.,2.,3.])' 'expected at least'
reject 'SELECT * FROM ml_stat_fit_simple([1.,2.,0./0.],[1.,2.,3.])' 'expected at least'
reject 'SELECT * FROM ml_stat_fit_simple([1.,2.,3.],[1.,2.,1e999])' 'expected at least'
reject "SELECT ml_stat_score_simple('simple-ols-v1',1,1e308,1e308)" 'overflow'
printf 'Negative cases OK. Output %s\n' "$out"
