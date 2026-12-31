CREATE TEMP TABLE sample_input AS SELECT * FROM (VALUES (3, 1.0), (1, NULL), (3, 1.0)) t(id, age);
CREATE TEMP VIEW forwarded AS SELECT * FROM sample_input;
SELECT IF(ml_stat_formula((SELECT list(column_name) FROM (DESCRIBE forwarded)), 'age','rcs',' 4 ', 'id + rcs(age, 4) + id') = 'rcs(age, 4) + id + id'
 AND ml_stat_formula(['x'],'x','s','5','z','cr') = 's(x, bs = ''cr'', k = 5) + z'
 AND ml_stat_formula(['x'],'x','s') = 's(x, bs = ''tp'')'
 AND ml_stat_formula(['x'],'x','I','2') = 'I(x^2)'
 AND ml_stat_formula(['x'],'x','ns','3') = 'ns(x, df = 3)'
 AND ml_stat_formula(['x'],'x','poly','2') = 'poly(x, degree = 2)'
 AND ml_stat_formula(['x'],'x','bs') = 'bs(x)'
 AND ml_stat_formula(['x'],'x') = 'x'
 AND NOT EXISTS (FROM forwarded EXCEPT ALL FROM sample_input)
 AND NOT EXISTS (FROM sample_input EXCEPT ALL FROM forwarded), 'Formula OK',error('formula')) AS result;
SELECT IF(count(*)=2 AND bool_and(ml_stat_formula(['age'], 'age', fn, arg, prev, bs) IS NOT DISTINCT FROM expected),
          'Formula rows OK',error('formula rows')) AS result
FROM (VALUES ('s','4','age',' ', 's(age, bs = ''tp'', k = 4) + age'),
             ('identity','','age + id','','age + id')) cases(fn,arg,prev,bs,expected);
