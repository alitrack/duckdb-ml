# Restricted cubic splines with fixed knots

```sql
.read methods/rcs.sql
FROM ml_stat_rcs_basis('dose',[0,1,2],[-1,0,1,2,3,NULL]);
```

The output `features` starts with the original value. Each of the first K−2 knots contributes a nonlinear column, giving K−1 columns without an intercept. The example gives `[1,0.25]` at 1 and `[3,3]` at 3. A missing value produces an all-null row in the original position. Use at least three strictly increasing finite knots with a finite span. Choose knots on training data only. This implements `Hmisc::rcspline.eval` with explicit knots, `inclx=TRUE` and `norm=2`. The right tail uses its analytic linear form. Automatic knot selection, other spline bases and R formula assembly are outside this implementation.

Pass `names`, `levels` and `features` to the [shared design](design.md). Keep the returned `variable` and `knots` with the trained dictionary and model. Recompute the basis with those values in a fresh process. Use the generated names unchanged because they include the knot vector and column index. The design rejects a different knot vector even at equal width. Keep all artifacts from a trusted fit together.

The [training fixture](../tests/rcs.sql) and [replay script](../tests/rcs.sh) show the complete OLS workflow. Run `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/rcs.sh` with the trusted local build from this revision and optional `DUCKDB_BIN`. Only fitting requires `ml`. Each generated variable is a separate numeric term. The default OLS partial F tests the last column alone. A joint test of nonlinearity requires testing all K−2 nonlinear columns together.

## Independent R reference

Run with Hmisc 5.1-1 in a scratch directory. Compare `basis` by input position and `pred` to the six retained score rows. The replay fixture inserts an extra missing value at position 3.

```r
library(Hmisc)
i=1:121
x=(i-61)/10
k=c(-4,-1.5,0,2,4.5)
y=3+x+x^2/5+((i*17)%%23)/10
x[i%%19==0]=NA
B=function(x,k) rcspline.eval(x,knots=k,inclx=TRUE,norm=2)
write.table(B(x,k),"basis",row.names=FALSE,col.names=FALSE)
fit=lm(y~B(x,k))
nd=data.frame(x=c(-8,-4,0,2.5,4.5,8))
p=cbind(predict(fit,nd,interval="confidence"),predict(fit,nd,interval="prediction")[,2:3])
write.table(p,"pred",row.names=FALSE,col.names=FALSE)
print(coef(fit),digits=16)
print(nobs(fit))
```
