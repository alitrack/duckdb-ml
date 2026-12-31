# A reusable numeric design for regression

[design.sql](design.sql) runs in DuckDB without `ml` or R. Declare the input names in order. An empty level list marks a numeric variable. For a factor, list every permitted label with the reference first. Supply the same row order for outcomes and predictors, using a stable unique subject key. Cast mixed row elements to text before constructing lists to avoid implicit numeric conversion of labels like `01`.

```sql
.read methods/design.sql
CREATE TEMP TABLE training AS FROM ml_stat_fit_design(
 ['age','stage','arm'],[[],['II','I','III'],['control','drug']],
 [['52','II','drug'],['61','I','control'],[NULL,'III','drug'],['48','III','drug']],
 [['age','stage'],['stage','arm']]);
SELECT row_ids,excluded_ids,features,term_map FROM training;
COPY (SELECT dictionary FROM training) TO 'design.parquet' (FORMAT PARQUET);
```

This encoding example keeps rows 1, 2 and 4. It has too few subjects to fit the eight columns. `ml_stat_apply_design` preserves all training columns even when a prediction batch contains just one level.

```sql
.read methods/design.sql
FROM ml_stat_apply_design((SELECT dictionary FROM read_parquet('design.parquet')),
 ['age','stage','arm'],[['55','II','control']]);
```

## Contract

- Each call returns one row. `row_ids` and `excluded_ids` are one-based positions in that call. Any SQL NULL predictor excludes that subject. Supply valid nonmissing values even on excluded rows. Unknown levels, nonfinite numbers, invalid input order, absent training levels after exclusions and empty complete samples raise errors. Validate outcomes separately.
- `features` is a dense DOUBLE matrix without an intercept. Each K-level factor contributes K−1 treatment indicators. Main effects follow input order. Optional two-way products follow the declared pair order with the left component varying fastest. Repeated and reversed duplicate pairs are rejected. There is no formula parser, spline basis, imputation or rank check.
- `columns` gives machine identifiers for `ml_stat_fit_cox` and `ml_stat_score_cox`. Use the corresponding `term_map` entries for labels. `lhs` and `rhs` record variable, category and reference. `block_id` groups columns by input or interaction, starting at 1. To test one block via `ml_cox_summary` put it last and set `lr_last` to its width. A joint interaction test retains both main effects. A main-effect-only test in the presence of its interactions needs a deliberate model comparison.
- Align outcomes with `list_select(outcomes,row_ids)`. Save the versioned dictionary with the fitted model. In a new process call `ml_stat_apply_design`, pass its `columns` and `features` to the scorer and map predictions back with `row_ids[row_id]`. Keep the fitted dictionary and model together. Validate `columns` before using a scorer that does not check them itself.

## Verification

Run `ML_EXTENSION=/absolute/path/to/ml.duckdb_extension sh tests/design.sh` with trusted local `duckdb-ml` build from this revision and optional `DUCKDB_BIN`. The [training fixture](../tests/design.sql) checks the final eight-column interaction with a nested likelihood-ratio test. The [replay fixture](../tests/design_replay.sql) uses a fresh process with Parquet only. The R reference below reconstructs the synthetic design and Efron comparison.

```r
library(survival)
i <- 1:360
d <- data.frame(x=ifelse(i%%17==0,NA,i%%7-3),
 g=factor(ifelse(i%%23==0,NA,i%%3+1),levels=c(2,1,3)),
 h=factor(ifelse(i%%31==0,NA,i%%5+1),levels=c(4,1,3,2,5)),
 t=1+(i*7)%%29,e=as.numeric(i%%4!=0))
z <- d[complete.cases(d), ]
X <- model.matrix(~x+g+h+x:g+g:h,z)[,-1]
ctl <- coxph.control(eps=1e-11)
full <- coxph(Surv(t,e)~x+g+h+x:g+g:h,z,ties="efron",control=ctl)
base <- coxph(Surv(t,e)~x+g+h+x:g,z,ties="efron",control=ctl)
lr <- 2*(full$loglik[2]-base$loglik[2])
print(c(dim(X),lr,pchisq(lr,8,lower.tail=FALSE)))
nd <- data.frame(x=c(1,0,-1),g=factor(c(3,2,3),levels=levels(z$g)),
 h=factor(c(1,4,4),levels=levels(z$h)))
print(summary(survfit(full,newdata=nd),times=15)$surv)
```
