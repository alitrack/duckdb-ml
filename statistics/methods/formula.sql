-- Display text only. Never evaluate the returned fragment as code.
CREATE OR REPLACE TEMP MACRO ml_stat_formula(names0, x0, kind0 := '(none)', param0 := '', prior0 := '', basis0 := 'tp') AS (
 WITH args AS (
   SELECT CASE WHEN coalesce(x0,'')='' OR NOT coalesce(list_contains(names0,x0),false)
               THEN error('formula: choose an available column') ELSE x0 END AS fx,
          CASE WHEN coalesce(kind0,'')='' THEN error('formula: empty transform') ELSE kind0 END AS fk,
          trim(coalesce(param0,''), E' \t\r\n') AS fp,
          coalesce(nullif(trim(basis0, E' \t\r\n'),''),'tp') AS fb, coalesce(prior0,'') AS incoming
 ), rendered AS (
   SELECT CASE WHEN fk IN ('identity','(none)') THEN fx
          ELSE fk || '(' || fx ||
            CASE WHEN fk='s' THEN ', bs = ''' || fb || '''' || IF(fp='', '', ', k = ' || fp)
                 WHEN fp='' THEN ''
                 WHEN fk IN ('ns','bs') THEN ', df = ' || fp
                 WHEN fk='poly' THEN ', degree = ' || fp
                 WHEN fk='I' THEN '^' || fp
                 ELSE ', ' || fp END || ')' END AS current_term, incoming FROM args
 )
 SELECT concat_ws(' + ', current_term, nullif(array_to_string(list_filter(
   list_transform(string_split(incoming, '+'), lambda part: trim(part,E' \t\r\n')),
   lambda item: item <> '' AND item <> current_term), ' + '),'')) FROM rendered
);
