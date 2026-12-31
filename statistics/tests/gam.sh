#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${ML_EXTENSION:?Set ML_EXTENSION to a trusted build}"
case "$ML_EXTENSION" in *[!A-Za-z0-9_./-]*) exit 2;; /*) test -f "$ML_EXTENSION";; *) exit 2;; esac
mkdir -p artifacts
out=$(mktemp -d artifacts/gam.XXXXXXXX)
cli() { "${DUCKDB_BIN:-duckdb}" -bail -init /dev/null -list -noheader "$@"; }
cli -unsigned -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' -c "
CREATE TEMP TABLE joint_inputs AS WITH obs AS (SELECT i,x,ceil(v*16)/16 AS z,sin(1.3*i) AS a FROM (SELECT i,i/96.0 AS x,(i*37%97)/97.0 AS v FROM range(1,97) t(i)))
SELECT list([x,z,a] ORDER BY i) AS zs,list(1+(i%5)*0.4 ORDER BY i) AS ws,
 list(sin(7*x)+0.6*cos(5*z)+0.14*sin(i*2.1)+0.1*cos(0.61*i)+0.4*a*a ORDER BY i) AS ys FROM obs;
CREATE TEMP TABLE joint AS FROM ml_stat_fit_additive_gam_gaussian((SELECT zs FROM joint_inputs),(SELECT ys FROM joint_inputs),['x','z','a'],[8,6,5],(SELECT ws FROM joint_inputs));
SELECT IF(abs(edf-13.5500721057818)<1e-5 AND abs(gcv-0.03467459814716167)<1e-8
 AND len(smooth_edf)=3 AND abs(smooth_edf[1]-5.96866305026)<1e-5 AND abs(smooth_edf[2]-3.952306645)<1e-5
 AND abs(smooth_edf[3]-2.6291024105)<1e-5,'Joint fit OK',error('joint fit')) FROM joint;
CREATE TEMP TABLE joint_linear AS FROM ml_stat_fit_additive_gam_gaussian(
 (SELECT zs FROM joint_inputs),(SELECT list_transform(ys,lambda y,i:y+0.4*(zs[i][3]-zs[i][3]*zs[i][3])) FROM joint_inputs),
 ['x','z','a'],[8,6],(SELECT ws FROM joint_inputs));
SELECT IF(abs(model.coefficients[1]-0.4025343474)<1e-6 AND abs(edf-11.911660958)<1e-5,'Joint linear OK',error('joint linear')) FROM joint_linear;
-- mgcv 1.9-1, GCV.Cp, including extrapolation and correlated terms.
CREATE TEMP TABLE joint_ci AS FROM ml_stat_infer_additive_gam_gaussian(
 (SELECT zs FROM joint_inputs),(SELECT ys FROM joint_inputs),['x','z','a'],[8,6,5],
 [[-0.1,0.6,0],[0.4,1.2,1],[1.2,-0.2,-1]],['x','z','a'],(SELECT ws FROM joint_inputs));
SELECT IF(model=(SELECT model FROM joint) AND abs(scale_est-0.029780397052)<1e-8 AND abs(residual_df-(96-edf))<1e-10
 AND len(tests)=3 AND tests[3].term='a' AND abs(tests[3].ref_df-3.08379149)<1e-5
 AND abs(tests[3].f_low-32.99337713)<1e-5 AND abs(tests[2].f_high-174.81952308)<1e-5
 AND len(points)=3 AND abs(points[1].se-0.14551777922)<1e-6 AND abs(points[2].estimate-1.39332907414)<1e-6
 AND abs(points[3].lower-(3.82546494282-1.95996398454*0.25767881735))<1e-6
 AND abs(points[3].upper-(3.82546494282+1.95996398454*0.25767881735))<1e-6,
 'Joint inference OK',error('joint inference')) FROM joint_ci;
CREATE TEMP TABLE weak_joint_inputs AS WITH obs AS (SELECT i,x,v AS z,sin(1.3*i) AS a FROM (SELECT i,i/96.0 AS x,(i*37%97)/97.0 AS v FROM range(1,97) t(i)))
SELECT list([x,z] ORDER BY i) AS zs,list(1+(i%5)*0.4 ORDER BY i) AS ws,
 list(sin(7*x)+0.025*cos(5*z)+0.14*sin(i*2.1)+0.1*cos(0.61*i) ORDER BY i) AS ys FROM obs;
CREATE TEMP TABLE weak_joint AS FROM ml_stat_infer_additive_gam_gaussian((SELECT zs FROM weak_joint_inputs),(SELECT ys FROM weak_joint_inputs),['x','z'],[8,6],[[-0.1,0.6],[0.4,1.2],[1.2,-0.2]],['x','z']);
SELECT IF(tests[2].term='z' AND abs(tests[2].p-0.1780932892)<1e-5 AND abs(points[2].se-0.04503719179)<1e-6,
 'Joint weak term OK',error('joint weak term')) FROM weak_joint;
CREATE TEMP TABLE inp AS WITH obs AS (SELECT i,i/96.0 AS x,(i*37%97)/97.0 AS z,sin(1.3*i) AS a,
 ['A','B','C'][1+i%3] AS arm,['M','F'][1+i%2] AS sex FROM range(1,97)t(i))
SELECT list([x::VARCHAR,z::VARCHAR,arm,a::VARCHAR,sex] ORDER BY i) AS xs,list(1+(i%5)*0.4 ORDER BY i) AS ws,
 list(sin(7*x)+1*0.6*cos(5*z)+0.14*sin(i*1.87)+0.1*cos(0.61*i)+0.4*a
 +0.02*((arm='B')::INT-0.4*(arm='C')::INT)+0.03*(sex='M')::INT ORDER BY i) AS ys FROM obs;
CREATE TEMP TABLE fac AS FROM ml_stat_infer_factor_gam_gaussian((SELECT xs FROM inp),(SELECT ys FROM inp),
 ['x','z','arm','a','sex'],[8,6],[NULL,NULL,'C',NULL,'F'],[['-0.1','0.6','B','0','M'],['0.4','1.2','C','1','F'],['1.2','-0.2','A','-1','M']],['x','z','arm','a','sex'],(SELECT ws FROM inp));
-- mgcv summary(gam(y ~ s(x,k=8)+s(z,k=6)+arm+a+sex,weights=w)) pTerms.table
SELECT IF(ordinary_tests[1].term='arm' AND ordinary_tests[1].df=2 AND coefficients[1].reference_level='C'
 AND abs(ordinary_tests[1].f-1.79623462854)<1e-6 AND abs(ordinary_tests[1].p-0.17247643554)<1e-6
 AND abs(ordinary_tests[3].p-0.01221291983)<1e-6 AND abs(points[3].se-0.23702756351)<1e-6
 AND tests[1].term='x','Factor tests OK',error('factor tests')) FROM fac;
COPY fac TO '$out/factor.parquet' (FORMAT PARQUET);
CREATE TEMP TABLE simple_input AS WITH obs AS (SELECT i,i/96.0 AS x,(i*37%97)/97.0 AS z,sin(1.3*i) AS a,
 ['A','B','C'][1+i%3] AS arm,['M','F'][1+i%2] AS sex FROM range(1,97)t(i))
SELECT list([x::VARCHAR,arm,a::VARCHAR,sex] ORDER BY i) AS xs,list(1+(i%5)*0.4 ORDER BY i) AS ws,
 list(sin(7*x)+0*0.6*cos(5*z)+0.14*sin(i*1.87)+0.1*cos(0.61*i)+0.4*a
 +0.02*((arm='B')::INT-0.4*(arm='C')::INT)+0.03*(sex='M')::INT ORDER BY i) AS ys FROM obs;
CREATE TEMP TABLE simple_factor AS FROM ml_stat_infer_factor_gam_gaussian((SELECT xs FROM simple_input),(SELECT ys FROM simple_input),
 ['x','arm','a','sex'],[8],[NULL,'A',NULL,'F'],[['-0.1','B','0','M'],['0.4','C','1','F'],['1.2','A','-1','M']],['x','arm','a','sex']);
SELECT IF(abs(ordinary_tests[1].p-0.33738304524)<1e-6,'Single factor OK',error('single factor')) FROM simple_factor;
-- mgcv 1.9-1 Gaussian GCV, arm + s(x,by=arm,k=6), then arm*a + s(x,k=6).
CREATE TEMP TABLE obs AS WITH d AS (SELECT i,i/120.0 AS x,cos(1.13*i) AS a,['A','B','C'][1+i%3] AS arm FROM range(1,121)t(i))
SELECT list(x ORDER BY i) AS xs,list(arm ORDER BY i) AS labels,list([x::VARCHAR,arm,a::VARCHAR] ORDER BY i) AS rows_x,
 list(1+i%5*0.4 ORDER BY i) AS ws,list(0.13*sin(1.87*i)+0.1*cos(0.61*i)+0.3*(arm='B')::INT+
 if(arm='A',sin(7*x),if(arm='B',0.04*cos(5*x),0.4*sin(4*x))) ORDER BY i) AS ys FROM d;
CREATE TEMP TABLE curves AS FROM ml_stat_infer_by_gam_gaussian((SELECT xs FROM obs),(SELECT ys FROM obs),(SELECT labels FROM obs),'B',[-0.1,0.4,1.2],['B','A','B'],6,(SELECT ws FROM obs));
SELECT IF(group_test.df=2 AND abs(group_test.f-54.0349682358)<1e-5 AND tests[1].term='B'
 AND abs(tests[1].p-0.33421215268)<1e-6 AND abs(points[3].se-0.0791786128)<1e-6
 AND abs(points[1].estimate-0.37397622054)<1e-6,'By-level OK',error('by-level inference')) FROM curves;
CREATE TEMP TABLE contrast_input AS WITH d AS (SELECT i,i/120.0 AS x,cos(1.13*i) AS a,['A','B','C'][1+i%3] AS arm FROM range(1,121)t(i))
SELECT list(x ORDER BY i) AS xs,list(arm ORDER BY i) AS labels,list([x::VARCHAR,arm,a::VARCHAR] ORDER BY i) AS rows_x,
 list(1+i%5*0.4 ORDER BY i) AS ws,list(0.13*sin(1.87*i)+0.1*cos(0.61*i)+0.3*(arm='B')::INT+
 sin(7*x)+0.035*(arm='B')::INT*cos(5*x) ORDER BY i) AS ys FROM d;
CREATE TEMP TABLE contrast_fit AS FROM ml_stat_contrast_by_gam_gaussian(
 (SELECT xs FROM contrast_input),(SELECT ys FROM contrast_input),(SELECT labels FROM contrast_input),'C','B',[-0.1,0.4,1.2],6,(SELECT ws FROM contrast_input));
CREATE TEMP TABLE contrast_rev AS FROM ml_stat_contrast_by_gam_gaussian(
 (SELECT xs FROM contrast_input),(SELECT ys FROM contrast_input),(SELECT labels FROM contrast_input),'B','C',[-0.1,0.4,1.2],6,(SELECT ws FROM contrast_input));
-- R mgcv lpmatrix differences with Vp, plus a weighted lm nested test
-- merging only the two smooth blocks (group offsets remain unrestricted).
SELECT IF(c.shape_test.df1=5 AND c.shape_test.df2=102 AND abs(c.shape_test.p-0.838031002896)<1e-8
 AND abs(c.differences[2].estimate+0.284655017)<1e-6 AND abs(c.differences[2].se-0.059340819)<1e-6
 AND abs(c.differences[2].upper+0.168349149)<1e-6 AND c.differences[2].x=0.4
 AND abs(c.differences[2].upper+r.differences[2].lower)<1e-6 AND abs(c.shape_test.f-r.shape_test.f)<1e-8,
 'Curve contrast OK',error('curve contrast')) FROM contrast_fit c,contrast_rev r;
COPY contrast_fit TO '$out/contrast.parquet' (FORMAT PARQUET);
CREATE TEMP TABLE contrast_alt AS FROM ml_stat_contrast_by_gam_gaussian(
 (SELECT xs FROM obs),(SELECT ys FROM obs),(SELECT labels FROM obs),'C','B',[-0.1,0.4,1.2],6,(SELECT ws FROM obs));
SELECT IF(abs(shape_test.p/3.6759766669e-11-1)<1e-5 AND abs(differences[2].lower-0.010126532)<1e-6,
 'Shape signal OK',error('shape signal')) FROM contrast_alt;
-- R weighted lm on the common mgcv basis, qf and p.adjust over all three pairs.
CREATE TEMP TABLE bands AS FROM ml_stat_bands_by_gam_gaussian((SELECT xs FROM obs),(SELECT ys FROM obs),
 (SELECT labels FROM obs),[-0.1,0.4,1.2],6,(SELECT ws FROM obs));
SELECT IF(len(pairs)=3 AND abs(critical-4.05046947955937)<1e-8
 AND pairs[3].left_group='B' AND pairs[3].right_group='C'
 AND abs(pairs[1].shape_test.holm/9.0168339784e-42-1)<1e-6
 AND abs(pairs[1].shape_test.bh_fdr/6.7626254838e-42-1)<1e-6
 AND abs(pairs[3].shape_test.bonferroni/1.10279300007e-10-1)<1e-6
 AND abs(pairs[3].band[2].estimate+0.11483029929)<1e-7 AND abs(pairs[3].band[2].lower+0.36272875107)<1e-7
 AND abs(pairs[3].band[2].upper-0.13306815249)<1e-7,'Simultaneous OK',error('bands')) FROM bands;
SELECT IF(abs(critical-(SELECT critical FROM bands))<1e-10 AND len(pairs[1].band)=1,
 'Grid invariant OK',error('critical changes with grid')) FROM ml_stat_bands_by_gam_gaussian(
 (SELECT xs FROM obs),(SELECT ys FROM obs),(SELECT labels FROM obs),[0.4],6,(SELECT ws FROM obs));
COPY curves TO '$out/by.parquet' (FORMAT PARQUET);
CREATE TEMP TABLE interact_obs AS WITH d AS (SELECT i,i/120.0 AS x,cos(1.13*i) AS a,['A','B','C'][1+i%3] AS arm FROM range(1,121)t(i))
SELECT list(x ORDER BY i) AS xs,list(arm ORDER BY i) AS labels,list([x::VARCHAR,arm,a::VARCHAR] ORDER BY i) AS rows_x,
 list(1+i%5*0.4 ORDER BY i) AS ws,list(0.13*sin(1.87*i)+0.1*cos(0.61*i)+0.3*(arm='B')::INT+
 sin(7*x)+0.3*a+0.05*a*(arm='B')::int ORDER BY i) AS ys FROM d;
CREATE TEMP TABLE interact_fit AS FROM ml_stat_infer_interaction_gam_gaussian((SELECT rows_x FROM interact_obs),(SELECT ys FROM interact_obs),['x','arm','a'],[6],[NULL,'B',NULL],[['arm','a']],[['-0.1','B','0'],['0.4','A','1'],['1.2','B','-1']],['x','arm','a'],(SELECT ws FROM interact_obs));
SELECT IF(ordinary_tests[-1].variables=['arm','a'] AND ordinary_tests[-1].df=2
 AND abs(ordinary_tests[-1].p-0.1658683301)<1e-6 AND abs(points[2].se-0.03914783819)<1e-6
 AND coefficients[-1].rhs.variable_name='a','Interaction OK',error('interaction')) FROM interact_fit;
COPY interact_fit TO '$out/interact.parquet' (FORMAT PARQUET);
COPY joint TO '$out/joint.parquet' (FORMAT PARQUET);
CREATE TEMP TABLE inputs AS SELECT list(x ORDER BY i) AS xs,list(sin(7*x)+0.22*cos(i*2.1)+0.15*sin(i*0.7) ORDER BY i) AS ys FROM (SELECT i,i/64.0 AS x FROM range(1,65) t(i));
CREATE TEMP TABLE report AS FROM ml_stat_summary_gam_gaussian((SELECT xs FROM inputs),(SELECT ys FROM inputs));
SELECT IF(abs(adjusted_r_squared-0.9222844491811637)<1e-7 AND abs(deviance_explained-0.9290851620376095)<1e-7
 AND abs(scale_est-0.03938686427081296)<1e-8 AND abs(residual_df-57.48701186002224)<1e-5
 AND abs(smooth_edf-5.512988139977763)<1e-5,'GAM summary OK',error('gam summary')) FROM report;
SELECT IF(adjusted_r_squared IS NULL AND deviance_explained IS NULL AND scale_est=0 AND residual_df=4,
 'GAM constant OK',error('constant response')) FROM ml_stat_summary_gam_gaussian(range(6),repeat([3],6),4);
SELECT IF(abs(adjusted_r_squared-1)<1e-12 AND abs(deviance_explained-1)<1e-12 AND scale_est<1e-20,
 'GAM affine OK',error('affine response')) FROM ml_stat_summary_gam_gaussian(range(6),range(6),4);
CREATE TEMP TABLE inferred AS FROM ml_stat_infer_gam_gaussian((SELECT xs FROM inputs),(SELECT ys FROM inputs),[-0.2,0.43,1.3]);
-- summary.gam, confint.default and predict.gam(se.fit=TRUE). Fixed basis F via lm on the lpmatrix.
SELECT IF(i.model=r.model AND abs(i.intercept.estimate-0.03970467448070601)<1e-9
 AND abs(i.intercept.lower+0.008917436161694346)<1e-7 AND abs(i.p-0.1149693159054919)<1e-7
 AND abs(i.smooth_ref_df-6.655997525038467)<1e-5 AND i.smooth_p BETWEEN 0 AND 1e-8
 AND abs(i.basis_f-80.69056192284667)<1e-5 AND abs(i.basis_p/4.413970439910806e-28-1)<1e-5
 AND len(i.points)=3 AND abs(i.points[1].se-0.392334123099971)<1e-6
 AND abs(i.points[2].se-0.0583191001338056)<1e-6 AND abs(i.points[3].se-0.508811228442845)<1e-6
 AND abs(i.points[1].lower+1.57356346756909)<1e-6 AND abs(i.points[1].upper+0.0356419652049988)<1e-6,
 'GAM inference OK',error('gam inference')) FROM inferred i,report r;
CREATE TEMP TABLE weak_signal AS SELECT list(x ORDER BY i) AS xs,
 list(0.08*sin(7*x)+0.22*cos(i*2.1)+0.15*sin(i*0.7) ORDER BY i) AS ys
 FROM (SELECT i,ceil(i/2.0)/32.0 AS x FROM range(1,65) t(i));
SELECT IF(abs(smooth_p-0.1851788622948431)<1e-5,'GAM smooth OK',error('gam smooth'))
 FROM ml_stat_infer_gam_gaussian((SELECT xs FROM weak_signal),(SELECT ys FROM weak_signal),[0.5]);
COPY (FROM ml_stat_fit_weighted_gam_gaussian((SELECT xs FROM inputs),(SELECT ys FROM inputs),
 (SELECT list(1+(i%5)*0.4 ORDER BY i) FROM range(1,65) t(i)))) TO '$out/weighted.parquet' (FORMAT PARQUET);
SELECT IF(scale_est=0 AND adjusted_r_squared IS NULL AND deviance_explained IS NULL,
 'Weighted constant OK',error('weighted constant')) FROM ml_stat_fit_weighted_gam_gaussian(range(6),repeat([3],6),[1,2,3,1,2,3],4);
CREATE TEMP TABLE cov_inputs AS WITH obs AS (SELECT i,x,x+cos(i*0.8) AS a,(i%3=0)::INT AS b FROM (SELECT i,i/64.0 AS x FROM range(1,65) t(i)))
SELECT list(x ORDER BY i) xs,list([a,b] ORDER BY i) zs,list(1+(i%5)*0.4 ORDER BY i) ws,
 list(sin(7*x)+0.22*cos(i*2.1)+0.15*sin(i*0.7)+1.2*a-0.65*b ORDER BY i) ys FROM obs;
-- Weak signal, weighted fractional rank and unweighted linear limit (mgcv 1.9-1).
CREATE TEMP TABLE weak AS SELECT xs,zs,ws,list_transform(ys,lambda v,i: v-0.965*sin(7*xs[i])) AS ys FROM cov_inputs;
SELECT IF(abs(smooth_ref_df-1.387356926791433)<1e-5 AND abs(smooth_f_low-1.183599419077094)<1e-5
 AND abs(smooth_f_high-1.901191836459759)<1e-5 AND abs(smooth_p-0.2232759213714545)<1e-5,
 'Adjusted smooth OK',error('adjusted smooth'))
FROM ml_stat_infer_adjusted_gam_gaussian((SELECT xs FROM weak),(SELECT ys FROM weak),(SELECT zs FROM weak),['a','b'],[0.5],[[1,0]],['a','b'],8,(SELECT ws FROM weak));
SELECT IF(abs(smooth_ref_df-1)<1e-5 AND abs(smooth_f_low-2.28417440839)<1e-5
 AND abs(smooth_f_high-2.28417440839)<1e-5 AND abs(smooth_p-0.135948747)<1e-5,
 'Adjusted linear limit OK',error('adjusted linear limit'))
FROM ml_stat_infer_adjusted_gam_gaussian((SELECT xs FROM weak),(SELECT ys FROM weak),(SELECT zs FROM weak),['a','b'],[0.5],[[1,0]],['a','b'],8);
CREATE TEMP TABLE adjusted_ci AS
FROM ml_stat_infer_adjusted_gam_gaussian((SELECT xs FROM cov_inputs),(SELECT ys FROM cov_inputs),(SELECT zs FROM cov_inputs),['a','b'],[-0.2,0.43,1.3],[[0.1,1],[0.73,1],[1.6,1]],['a','b'],10,(SELECT ws FROM cov_inputs));
SELECT IF(len(parameters)=3 AND parameters[1].term='(Intercept)' AND parameters[2].term='a' AND parameters[3].term='b'
 AND abs(parameters[1].se-0.0200177319604605)<1e-7 AND abs(parameters[1].p-0.00107122268102854)<1e-8
 AND abs(parameters[2].t-58.5308434301706)<1e-5 AND abs(parameters[2].p/4.76574475398873e-51-1)<1e-5
 AND abs(parameters[3].lower+0.379791250257607)<1e-7 AND abs(parameters[3].upper+0.259985110284975)<1e-7
 AND len(points)=3 AND abs(points[1].se-0.266675110119883)<1e-6 AND abs(points[2].se-0.0416837754593991)<1e-6
 AND abs(points[3].lower-3.5067554962627)<1e-6 AND abs(points[3].upper-4.77450009830307)<1e-6,
 'Adjusted inference OK',error('adjusted inference')) FROM adjusted_ci;
COPY (FROM ml_stat_fit_adjusted_gam_gaussian((SELECT xs FROM cov_inputs),(SELECT ys FROM cov_inputs),(SELECT zs FROM cov_inputs),['a','b'],10,(SELECT ws FROM cov_inputs))) TO '$out/adjusted.parquet' (FORMAT PARQUET);
COPY (FROM report) TO '$out/model.parquet' (FORMAT PARQUET);"
replay() {
 cli -cmd 'SET autoinstall_known_extensions=false; SET autoload_known_extensions=false; LOAD parquet;' \
     -cmd '.read core.sql' "$@"
}
# R 4.3.3, mgcv 1.9-1, gam(y ~ s(x,bs='tp',k=10), method='GCV.Cp',
# control=gam.control(mgcv.tol=1e-12)), predict on the seven points below.
replay -c "CREATE TEMP TABLE joint AS FROM '$out/joint.parquet';
SELECT IF(count(*)=3 AND countif(abs(fit-expected)<1e-6)=3,'Joint replay OK',error('joint replay'))
FROM ml_stat_score_additive_gam_gaussian((SELECT model FROM joint),[[-0.1,0.6,0],[0.4,1.2,1],[1.2,-0.2,-1]],['x','z','a']) FULL JOIN (VALUES (1,-1.09756557925),(2,1.39332907414),(3,3.82546494282)) ref(row_id,expected) USING(row_id);
CREATE TEMP TABLE saved AS FROM '$out/model.parquet';
-- mgcv::gam(y ~ a + b + s(x,k=10), weights=w), same GCV controls as above.
CREATE TEMP TABLE adj AS FROM '$out/adjusted.parquet';
SELECT IF(abs(parametric_intercept+0.06915595473265819)<1e-7 AND abs(model.coefficients[1]-1.204539239460531)<1e-7
 AND abs(model.coefficients[2]+0.3198881802712911)<1e-7 AND abs(edf-9.262422785982048)<1e-5
 AND abs(smooth_edf-6.262422785982048)<1e-5 AND abs(adjusted_r_squared-0.988849184767799)<1e-7,
 'Adjusted summary OK',error('adjusted summary')) FROM adj;
SELECT IF(count(*)=3 AND countif(abs(fit-expected)<1e-6)=3,'Adjusted replay OK',error('adjusted replay'))
 FROM ml_stat_score_adjusted_gam_gaussian((SELECT model FROM adj),[-0.2,0.43,1.3],[[0.1,1],[0.73,1],[1.6,1]],['a','b'])
 FULL JOIN (VALUES (1,-1.02575577900294),(2,0.57779810480497),(3,4.14062779728288)) ref(row_id,expected) USING(row_id);
CREATE TEMP TABLE weighted_fit AS FROM '$out/weighted.parquet';
SELECT IF(abs(edf-6.507609261607867)<1e-5 AND abs(gcv-0.08027938869463032)<1e-8
 AND abs(scale_est-0.07211646848548355)<1e-8 AND abs(deviance_explained-0.9285608254413898)<1e-7
 AND abs(adjusted_r_squared-0.9217180814363025)<1e-7,'Weighted summary OK',error('weighted summary')) FROM weighted_fit;
SELECT IF(count(*)=3 AND countif(abs(fit-expected)<1e-6)=3,'Weighted replay OK',error('weighted replay'))
 FROM ml_stat_score_gam_gaussian((SELECT model FROM weighted_fit),[-0.2,0.43,1.3])
 FULL JOIN (VALUES (1,-0.75491226250366),(2,0.126443090756305),(3,2.62801826404173)) ref(row_id,expected) USING(row_id);
SELECT IF(n=64 AND k=10 AND abs(edf-6.51298813997776)<1e-5 AND abs(gcv-0.0438491970929006)<1e-8,
 'GAM diagnostics OK',error('gam diagnostics')) FROM saved;
CREATE TEMP TABLE predictions AS FROM ml_stat_score_gam_gaussian((SELECT model FROM saved),[-0.2,0,0.15,0.43,0.75,1,1.3]);
SELECT IF(count(*)=7 AND countif(abs(fit-expected)<1e-6)=7
 AND NOT EXISTS (FROM duckdb_extensions() WHERE extension_name='ml' AND loaded),
 'GAM replay OK',error('gam replay')) FROM predictions FULL JOIN (VALUES
(1,-0.804602716387046),
(2,0.16978352153863),
(3,0.832956843213408),
(4,0.127656415415353),
(5,-0.834009678067033),
(6,0.639010001328885),
(7,2.61192819466938)) ref(row_id,expected) USING(row_id);"
replay -c "CREATE TEMP TABLE fac AS FROM '$out/factor.parquet';
SELECT IF(count(*)=3 AND countif(abs(fit-[-1.03714696446,1.32863321602,2.93454631589][row_id])<1e-6)=3,
 'Factor replay OK',error('factor replay')) FROM ml_stat_score_factor_gam_gaussian((SELECT model FROM fac),[['-0.1','0.6','B','0','M'],['0.4','1.2','C','1','F'],['1.2','-0.2','A','-1','M']],['x','z','arm','a','sex']);"
replay -c "CREATE TEMP TABLE curves AS FROM '$out/by.parquet';
SELECT IF(count(*)=3 AND countif(abs(fit-[0.37397622054,0.3300959541,0.3122708708][row_id])<1e-6)=3,
 'by replay OK',error('by replay')) FROM ml_stat_score_by_gam_gaussian((SELECT model FROM curves),[-0.1,0.4,1.2],['B','A','B']);"
replay -c "CREATE TEMP TABLE curves AS FROM '$out/interact.parquet';
SELECT IF(count(*)=3 AND countif(abs(fit-[-0.21737383196,0.626159358,2.043638499][row_id])<1e-6)=3,
 'interact replay OK',error('interact replay')) FROM ml_stat_score_factor_gam_gaussian((SELECT model FROM curves),[['-0.1','B','0'],['0.4','A','1'],['1.2','B','-1']],['x','arm','a']);"
replay -c "CREATE TEMP TABLE saved AS FROM '$out/contrast.parquet';
SELECT IF(abs(sum(IF(row_id=1,fit,-fit))-(SELECT differences[2].estimate FROM saved))<1e-10 AND count(*)=2,
 'Contrast replay OK',error('contrast replay')) FROM ml_stat_score_by_gam_gaussian((SELECT model FROM saved),[0.4,0.4],['C','B']);"
reject() {
 if replay -c "$2" >"$out/error" 2>&1; then exit 1; fi
 grep -F "$1" "$out/error" >/dev/null || { cat "$out/error"; exit 1; }
}
reject 'gam: invalid model' "FROM ml_stat_score_gam_gaussian((SELECT struct_update(model,weights:=[1.0]) FROM '$out/model.parquet'),[1]);"
reject 'gam: expected finite' "FROM ml_stat_score_gam_gaussian((SELECT model FROM '$out/model.parquet'),[1,NULL]);"
reject 'column order' "FROM ml_stat_score_adjusted_gam_gaussian((SELECT model FROM '$out/adjusted.parquet'),[1],[[1,2]],['b','a']);"
reject 'invalid covariate rows' "FROM ml_stat_score_adjusted_gam_gaussian((SELECT model FROM '$out/adjusted.parquet'),[1],[[1]],['a','b']);"
reject 'invalid covariate rows' "FROM ml_stat_score_adjusted_gam_gaussian((SELECT model FROM '$out/adjusted.parquet'),[1],[[NULL,1]],['a','b']);"
reject 'column order' "FROM ml_stat_score_additive_gam_gaussian((SELECT model FROM '$out/joint.parquet'),[[1,2,3]],['z','x','a']);"
reject 'invalid additive rows' "FROM ml_stat_score_additive_gam_gaussian((SELECT model FROM '$out/joint.parquet'),[[1,NULL,3]],['x','z','a']);"
reject 'unobserved reference' "FROM ml_stat_learn_design(['arm'],['C'],[['A'],['B']]);"
reject 'complete training rows' "FROM ml_stat_learn_design(['arm'],['A'],[['A'],[NULL]]);"
reject 'unknown level' "FROM ml_stat_score_factor_gam_gaussian((SELECT model FROM '$out/factor.parquet'),[['-0.1','0.6','D','0','M'],['0.4','1.2','C','1','F'],['1.2','-0.2','A','-1','M']],['x','z','arm','a','sex']);"
reject 'unknown or misaligned' "FROM ml_stat_score_by_gam_gaussian((SELECT model FROM '$out/by.parquet'),[1],['D']);"
reject 'invalid by-level model' "FROM ml_stat_score_by_gam_gaussian((SELECT struct_update(model,coefficients:=[]) FROM '$out/by.parquet'),[1],['B']);"
for pair in "'A','A'" "'A','Z'"; do
 if cli -unsigned -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' \
    -c "FROM ml_stat_contrast_by_gam_gaussian([1,2],[1,2],['A','B'],$pair,[1],4);" > "$out/error" 2>&1; then exit 1; fi
 grep -F 'two distinct observed groups' "$out/error" >/dev/null
done
if cli -unsigned -cmd "LOAD '$ML_EXTENSION'" -cmd '.read core.sql' -cmd '.read fit.sql' \
 -c "FROM ml_stat_bands_by_gam_gaussian([1,2],[1,2],['A','B'],[]);" > "$out/error" 2>&1; then exit 1; fi
grep -F 'invalid band grid' "$out/error" >/dev/null
