# Binary logistic regression with a saved design

Run `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/logit.sh` with the trusted local `duckdb-ml` build from this revision and optionally set `DUCKDB_BIN`. Training requires `ml_logit_summary` with `lr_last`.

## Train once

Load the extension in the training process. This small example illustrates a two-level factor with a wide interval.

```sql
.read methods/design.sql
.read methods/logit_fit.sql
CREATE TEMP TABLE fit AS FROM ml_stat_fit_logit(['arm'],[['A','B']],
 [['A'],['A'],['A'],['A'],['B'],['B'],['B'],['B']],[0,0,0,1,0,1,1,1]);
SELECT estimates[2].odds_ratio,lr FROM fit;
COPY (SELECT dictionary,model FROM fit) TO 'logit.parquet' (FORMAT PARQUET);
```

`ml_stat_fit_logit(names, levels, rows, outcomes, pairs)` takes the [design](design.md) inputs plus a binary outcome list in the same stable unique key order. Omit the last argument for main effects only. Predictor exclusions precede fitting. Supply one outcome per original row and complete numeric 0/1 values for retained rows. `row_ids` and `excluded_ids` refer to one-based input positions. The fit uses an intercept, independent observations and unpenalized maximum likelihood. Rank deficiency or separation can prevent fitting.

`estimates[1]` is the intercept. `estimates[j+1]` maps to `term_map[j]` and includes the coefficient, standard error, Wald z and p, odds ratio and 95% Wald limits (`or_low`, `or_high`). The reference category has no coefficient. In interaction models a main effect is conditional on the other interacting predictors being at reference or zero. Exponentiating an interaction coefficient gives a ratio of odds ratios.

`lr` tests the last block (`tested_block`) jointly against the model retaining every earlier column on exactly the same subjects. Put the factor of interest last for an additive model or the desired interaction last in the pair list. An all-column test uses the intercept as baseline. `report` includes the full-model test against the intercept, diagnostics and fitted probabilities in retained order. Only persist the dictionary and model for scoring.

## Score in a new DuckDB process

```sql
SET autoinstall_known_extensions=false;
SET autoload_known_extensions=false;
LOAD parquet;
.read methods/design.sql
.read methods/logit_score.sql
CREATE TEMP TABLE saved AS FROM read_parquet('logit.parquet');
FROM ml_stat_score_logit((SELECT model FROM saved),(SELECT dictionary FROM saved),
 ['arm'],[['B'],[NULL],['A']]);
```

Expect probabilities of outcome 1 near 0.75 and 0.25 at positions 1 and 3. `eta` is the log odds. Missing predictors leave gaps in `row_id`. Unknown levels fail. Keep the model and dictionary paired.

## R reference for the [regression fixture](../tests/logit.sql)

Run in a scratch directory. The two comparisons remove g and g:h respectively. The files contain only synthetic reference values.

```r
options(digits=17)
i=1:360
z=na.omit(data.frame(x=ifelse(i%%17==0,NA,i%%7-3),g=factor(ifelse(i%%23==0,NA,i%%3+1),levels=c(2,1,3)),h=factor(ifelse(i%%31==0,NA,i%%5+1),levels=c(4,1,3,2,5)),y=as.numeric((i*37+i*i)%%101<40+6*(i%%7-3)+8*(i%%3==1))))
for (f in list(y~x+h+g,y~x+g+h+x:g+g:h)) {
 a=glm(f,z,family=binomial(),control=glm.control(epsilon=1e-13)); b=update(a,if(length(coef(a))==18) .~.-g:h else .~.-g)
 k=length(coef(a))-length(coef(b)); lr=deviance(b)-deviance(a);cf=coef(summary(a)); v=coef(a); s=cf[,2]*qnorm(.975)
 nd=data.frame(x=c(1,0,-1),g=factor(c(3,2,3),levels=levels(z$g)),h=factor(c(1,4,4),levels=levels(z$h)))
 print(c(nrow(z),sum(z$y),k,lr,pchisq(lr,k,lower.tail=FALSE),predict(a,nd,type="response")))
 write.table(cbind(cf,exp(v),exp(v-s),exp(v+s)),paste0('coef',k),row.names=F,col.names=F)
 write.table(cbind(as.integer(rownames(z)),fitted(a)),paste0('fit',k),row.names=F,col.names=F)
}
```
