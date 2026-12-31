-- timeROC iid=TRUE and compare(adjusted=FALSE), independent of the SQL implementation.
CREATE TEMP TABLE ci AS FROM ml_stat_time_auc_ci([1,2,3,4,5,6,7,8],[1,0,3,1,3,1,0,1],[4,3,1,2,2,4,1,3],5.5);
CREATE TEMP TABLE paired AS FROM ml_stat_compare_time_auc([1,2,3,4,5,6,7,8],[1,0,3,1,3,1,0,1],[4,3,1,2,2,4,1,3],[1,3,2,4,3,1,2,4],5.5);
WITH gold(def,estimate,sd,lo,hi,p) AS (VALUES
 (1,0.5641025641025641,0.27286308976131268,2.93,109.89,0.93963045852464522),
 (2,0.6846153846153845,0.20854408259348284,27.59,109.34,0.74919714184305308))
SELECT CASE WHEN count(*)=2 AND countif(abs(estimate-auc)<1e-12 AND abs(auc-auc_a)<1e-12
 AND abs(se-sd)<1e-12 AND abs(se_a-sd)<1e-12 AND abs(p-p_value)<1e-12
 AND round(ci.lower_ci*100,2)=lo AND round(ci.upper_ci*100,2)=hi
 AND abs(paired.lower_ci-(difference-1.959963984540054*se_diff))<1e-12)=2
 THEN 'AUC inference OK' ELSE error('AUC inference mismatch') END AS result
FROM gold FULL JOIN ci USING(def) FULL JOIN paired USING(def);
-- Simultaneous censoring, tied scores and events on the horizon. Checked by case-weight perturbation.
WITH a AS (FROM ml_stat_compare_time_auc([1, 1, 2, 3, 9, 10, 5, 1, 2, 4, 2, 5, 4, 10, 4, 8],[1, 0, 3, 1, 0, 1, 1, 0, 0, 3, 3, 0, 1, 3, 1, 3],[2, 2, 2, 4, 3, 3, 2, 3, 5, 4, 1, 3, 0, 5, 3, 4],[5, 3, 0, 4, 2, 1, 5, 1, 3, 0, 3, 5, 4, 5, 0, 5],5.0)),
b AS (FROM ml_stat_compare_time_auc([8, 4, 10, 4, 5, 2, 4, 2, 1, 5, 10, 9, 3, 2, 1, 1],[3, 1, 3, 1, 0, 3, 3, 0, 0, 1, 1, 0, 1, 3, 0, 1],[4, 3, 5, 0, 3, 1, 4, 5, 3, 2, 3, 3, 4, 2, 2, 2],[5, 0, 5, 4, 5, 3, 0, 3, 1, 5, 1, 2, 4, 0, 3, 5],5.0))
SELECT CASE WHEN count(*)=2 AND countif(abs(a.se_diff-b.se_diff)<1e-12 AND abs(a.p_value-b.p_value)<1e-12
 AND abs(a.se_diff-IF(def=1,0.22305060941577062,0.2344864150041445))<1e-9)=2
 THEN 'Grouped AUC OK' ELSE error('tied AUC mismatch') END AS result FROM a FULL JOIN b USING(def);
SELECT CASE WHEN countif(difference=0 AND se_diff=0 AND p_value IS NULL AND z IS NULL)=2
 THEN 'Identical markers OK' ELSE error('degenerate test') END AS result
FROM ml_stat_compare_time_auc([1,2,3,4,5,6,7,8],[1,0,3,1,3,1,0,1],[4,3,1,2,2,4,1,3],[4,3,1,2,2,4,1,3],5.5);
SELECT CASE WHEN countif(auc IS NULL AND se IS NULL AND lower_ci IS NULL)=2
 THEN 'Missing cases OK' ELSE error('unexpected estimate') END AS result FROM ml_stat_time_auc_ci([1,2,3,4,5,6,7,8],[1,0,3,1,3,1,0,1],[4,3,1,2,2,4,1,3],0);
SELECT CASE WHEN countif(se IS NULL AND upper_ci IS NULL)=2 AND countif(auc=0.5)=1
 THEN 'No censor support OK' ELSE error('unsupported inference') END AS result
FROM ml_stat_time_auc_ci([1,2,3],[1,2,0],[1,1,1],3);
SELECT CASE WHEN abs(ml_stat__auc_tail(3.0::DOUBLE)-0.00269979606326019)<1e-14
 AND abs(ml_stat__auc_z(0.99)-2.5758293035489)<1e-13 AND abs(ml_stat__auc_z(0.9)-1.64485362695147)<1e-13
 THEN 'Normal tail OK' ELSE error('normal tail mismatch') END AS result;
