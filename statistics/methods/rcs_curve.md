# Restricted cubic spline dose-response curves

Use the trusted local `duckdb-ml` build from this revision for fitting. With `ml` loaded, run this example from the `statistics/` directory. The fixture builds three models on the same synthetic data.

```sql
.read methods/rcs.sql
.read methods/rcs_knots.sql
.read methods/rcs_fit.sql
.read tests/rcs_curve.sql
SELECT model.method,knots,overall,nonlinear FROM fitted;
COPY (SELECT model,knots FROM fitted) TO 'curves.parquet' (FORMAT PARQUET);
```

`ml_stat_fit_rcs(method, exposure, event, time0 := [], adjust0 := [], nk0 := 5, knots0 := [])` takes parallel lists in stable subject order. Use `logit` with binary outcomes and no times, or `efron` or `breslow` with positive follow-up and right-censored event indicators. Outcomes and times must be complete. Optional adjustment rows are numeric and rectangular. Use a fixed coding for factors. Rows missing any predictor are excluded before knot selection. `row_ids` gives one-based retained positions. A single exposure enters additively without interactions.

Use `ml_stat_rcs_knots(values,nk)` separately or supply explicit increasing knots to override selection. Automatic selection requires at least six finite nonmissing values and 3 to 9 requested knots. It uses type 7 quantiles with 10% outer tails for three knots, 5% for four through six and 2.5% above six. It handles frequent extremes, the fifth order statistics for samples under 100 and interior distinct values for limited support. Check the actual `knots` length after duplicates merge. For extreme ties it does not implement Hmisc's alternate expanded probability grid. Fewer than three distinct resulting knots require manual selection. A valid basis can still yield a singular fit.

For K actual knots, `overall` compares the full model with adjustment terms alone (K−1 df). `nonlinear` retains the linear exposure (K−2 df). Both are likelihood ratio tests on identical rows, using partial likelihood for Cox. Each test fits the full model separately through `lr_last`. The curve uses slopes and their covariance from the overall fit. The saved object supports relative effects only.

## Replay from a fresh DuckDB process

```sql
SET autoinstall_known_extensions=false;
SET autoload_known_extensions=false;
LOAD parquet;
.read methods/rcs.sql
.read methods/rcs_curve.sql
CREATE TEMP TABLE saved AS FROM read_parquet('curves.parquet');
FROM ml_stat_rcs_curve((SELECT model FROM saved WHERE model.method='efron'),(SELECT knots FROM saved WHERE model.method='efron'),1.25,[-10,0,1.25,10]);
```

`ml_stat_rcs_curve(model,knots,reference,grid)` preserves grid order. For each exposure, d is its basis minus the reference basis. The ratio is exp(dᵀβ) and the log-scale standard error is √(dᵀVd). Intercept and fixed adjustment terms cancel. The reference ratio and bounds equal one. Limits are pointwise Wald intervals conditional on the fitted knots. Values outside observed support are extrapolations. Use finite, nonmissing grid values and trusted matched model and knot objects. Shape checks cannot authenticate saved parameters.

## Reproduce the synthetic comparison

Run `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/rcs_curve.sh`. For an independent reference use Hmisc 5.1-1 and survival in an empty directory. The test samples the endpoints, zero and reference from the 81-point grid.

```r
library(Hmisc)
library(survival)
i=1:360
x=ifelse(i%%23==0,NA,(i*71)%%361/20-9)
z=ifelse(i%%31==0,NA,i%%7-3)
y=as.numeric(((i*37+i*i)%%101)<35+4*z+0.75*x*x)
t=1+(i*7)%%29+floor(abs(x)*2)
e=as.numeric(i%%4!=0)
j=complete.cases(x,z)
x=x[j]; z=z[j]; y=y[j]; t=t[j]; e=e[j]
k=rcspline.eval(x,nk=5,knots.only=TRUE)
B=function(v) rcspline.eval(v,knots=k,inclx=TRUE)
b=B(x)
grid=seq(-10,10,.25)
delta=sweep(B(grid),2,B(1.25)[1,],'-')
options(digits=16)
print(k); print(length(x))
for(m in c('logit','efron','breslow')) {
 f=if(m=='logit') glm(y~z+b,family=binomial(),control=glm.control(epsilon=1e-15)) else coxph(Surv(t,e)~z+b,ties=m,control=coxph.control(eps=1e-10,toler.chol=1e-13))
 r=update(f,.~z); a=update(f,.~z+x)
 L=function(o) 2*as.numeric(logLik(f)-as.numeric(logLik(o)))
 stats=c(L(r),pchisq(L(r),4,lower.tail=FALSE),L(a),pchisq(L(a),3,lower.tail=FALSE))
 print(stats)
 ix=tail(seq_along(coef(f)),4)
 V=vcov(f)[ix,ix]
 h=drop(delta%*%coef(f)[ix]);se=sqrt(rowSums((delta%*%V)*delta))
 out=cbind(grid,exp(h),exp(h-qnorm(.975)*se),exp(h+qnorm(.975)*se))
 print(out[41,]);write.table(out,m,row.names=FALSE,col.names=FALSE)
 write(c(stats,coef(f)[ix],V),paste0(m,'.stats'),ncolumns=1)
}
```
