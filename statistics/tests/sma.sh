#!/bin/sh
set -eu
out=$(mktemp -d)
trap 'rm -f "$out/model.parquet"; rmdir "$out"' EXIT
plain() { "${DUCKDB_BIN:-duckdb}" -bail -init /dev/null -list -noheader \
 -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet; LOAD json' \
 -cmd '.read core.sql' "$@"; }
plain <<SQL
create temp table q as from (values (1,[1,2,4,3,5,4],3),(2,[2,2,2,2,2,2],4),(3,[2,3,4,5],1)) t(id,obs,kmax);
create temp table best as select q.id,q.obs,o.width from q,lateral ml_stat_sma_order(q.obs,q.kmax) o where selected;
create temp table f as select b.id,b.width,r.* from best b,lateral ml_stat_fit_sma(b.obs,b.width) r;
SELECT IF(count(*)=3 AND countif(id=1 AND width=2 AND n_used=4 AND fitted=[NULL,NULL,1.5,3,3.5,4]
 AND residuals=[NULL,NULL,2.5,0,1.5,0] AND model.history=[5,4])=1
 AND countif(id IN (2,3) AND width=1)=2,'SMA fit OK',error('SMA fit mismatch')) FROM f;
SELECT IF(count(*)=3 AND min(n_used)=3 AND max(n_used)=3 AND countif(selected AND width=2
 AND abs(rmse-sqrt(0.75))<1e-12)=1,'SMA order OK',error('SMA order mismatch'))
 FROM ml_stat_sma_order([1,2,4,3,5,4],3);
COPY (SELECT id,model FROM f) TO '$out/model.parquet' (FORMAT parquet);
SQL
plain -cmd "CREATE TEMP TABLE f AS FROM '$out/model.parquet'" <<'SQL'
SELECT IF(count(*)=12 AND list(prediction ORDER BY horizon) FILTER(id=1)=[4.5,4.25,4.375,4.3125]
 AND countif(id=2 AND prediction=2)=4 AND countif(id=3 AND prediction=5)=4
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'SMA replay OK',error('SMA replay mismatch')) FROM f,LATERAL ml_stat_forecast_sma(f.model,4);
SQL
for expr in 'fit_sma([1,2],1.5)' 'fit_sma([1,NULL,3],1)' 'sma_order([1,2],0)' 'sma_order([1,2],2)' \
 'sma_order(range(2000),1000)' "forecast_sma({'kind':'sma-v1','history':[1,NULL]},2)" \
 "forecast_sma({'kind':'sma-v1','history':[1]},1.1)" "forecast_sma({'kind':'bad','history':[1]},1)"; do
 if msg=$(plain -c "FROM ml_stat_$expr" 2>&1); then exit 1; fi
 printf '%s\n' "$msg" | grep -F 'SMA:' >/dev/null
done
