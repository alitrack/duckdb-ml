# Multiple linear regression with independent interval prediction

Use the local `duckdb-ml` build from this revision for training. Run `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/ols_design.sh` with an optional `DUCKDB_BIN`. The original [simple regression](ols.sql) remains independent.

## Training

Load the trusted extension first. `ml_stat_fit_ols(names, levels, rows, outcomes, pairs)` takes the [shared design](design.md) with an optional list of interaction pairs. Use identical unique key order for rows and outcomes. Provide one numeric outcome per input position. Retained outcomes must be finite. Predictor omissions are recorded in `excluded_ids`.

```sql
.read methods/design.sql
.read methods/ols_fit.sql
CREATE TEMP TABLE fit AS FROM ml_stat_fit_ols(['x','arm'],[[],['A','B']],
 [['1','A'],['2','A'],['3','A'],['4','A'],['5','B'],['6','B'],['7','B'],['8','B']],
 [2,4,3,7,6,7,9,12]);
SELECT estimates,block_f FROM fit;
COPY (SELECT model,dictionary FROM fit) TO 'ols.parquet' (FORMAT PARQUET);
```

`estimates[1]` is the intercept. Match `estimates[j+1]` to `term_map[j]`. Each slope includes a classical standard error, t statistic, two-sided p, 95% limits and a per-column VIF. `block_f` tests the final term jointly, retaining all preceding columns. Put the desired factor last in an additive design or put the interaction last in the pairs. `report.f_statistic` tests all slopes. The partial F statistic uses the full fit covariance and residual degrees of freedom, equivalent to comparing nested least squares fits on the same subjects.

`report` is JSON. Align its fitted values, residuals and `diagnostics.rows` to `row_ids`. Robust standard errors HC0 through HC3 are separate from the classical tests and intervals. The diagnostic fit needs at least two residual degrees of freedom. Singular designs, perfect fits, unit leverage and unstable deletion diagnostics can fail. This method covers unweighted full-rank OLS with an intercept. It does not import RDS or construct splines.

## Independent prediction

```sql
SET autoinstall_known_extensions=false;
SET autoload_known_extensions=false;
LOAD parquet;
.read methods/design.sql
.read methods/ols_score.sql
CREATE TEMP TABLE saved AS FROM read_parquet('ols.parquet');
FROM ml_stat_score_ols((SELECT model FROM saved),(SELECT dictionary FROM saved),
 ['x','arm'],[['3','B'],[NULL,'A'],['6','B']]);
```

`row_id` retains the original input position. `conf_low` and `conf_high` bound the conditional mean. `pred_low` and `pred_high` bound a single future response. Both intervals use 95% coverage under the classical independent Gaussian constant-variance model. For standardized design row z and column-major covariance factor F, leverage is `1/n + ||Fᵀz||²`. The prediction variance adds one residual variance. Keep the dictionary and model together as trusted outputs. Shape and finiteness checks cannot detect arbitrary changes to saved parameters.

## R reference for [the synthetic fixture](../tests/ols_design.sql)

Run in a scratch directory to generate the reference tables.

```r
options(digits=17)
i=1:360
z=na.omit(data.frame(x=ifelse(i%%17==0,NA,i%%7-3),g=factor(ifelse(i%%23==0,NA,i%%3+1),levels=c(2,1,3)),h=factor(ifelse(i%%31==0,NA,i%%5+1),levels=c(4,1,3,2,5)),y=10+2*(i%%7-3)+3*(i%%3==0)+((i*37+i*i)%%101)/10))
for (f in list(y~x+h+g,y~x+g+h+x:g+g:h)) {
 a=lm(f,z); b=update(a,if(length(coef(a))==18) .~.-g:h else .~.-g)
 k=length(coef(a))-length(coef(b)); print(anova(b,a)); print(summary(a)$r.squared)
 nd=data.frame(x=c(1,0,-1),g=factor(c(3,2,3),levels=levels(z$g)),h=factor(c(1,4,4),levels=levels(z$h)))
 save_table=function(t,s) write.table(t,paste0(s,k),row.names=FALSE,col.names=FALSE)
 save_table(cbind(coef(summary(a)),confint(a)),"coef")
 save_table(cbind(as.integer(rownames(z)),fitted(a),resid(a),hatvalues(a),rstandard(a),rstudent(a),cooks.distance(a),dffits(a)),"rows")
 save_table(cbind(predict(a,nd,interval="confidence"),predict(a,nd,interval="prediction")[,2:3]),"pred")
 print(unlist(anova(b,a)[2,5:6]))
}
```
