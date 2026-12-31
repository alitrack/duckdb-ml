-- Replicate 0 is the identity. All other draws use independent counter positions.
CREATE OR REPLACE TEMP MACRO ml_stat_bootstrap_rows(sample_size,repeats := 200,seed := 42) AS TABLE
WITH params AS MATERIALIZED (
 SELECT sample_size::DOUBLE AS sz,repeats::DOUBLE AS reps,seed::DOUBLE AS key_value
), checked AS MATERIALIZED (
 SELECT sz::BIGINT AS n,reps::BIGINT AS b,key_value::BIGINT AS salt FROM params WHERE CASE
 WHEN sz IS NULL OR sz<>floor(sz) OR sz<2 OR reps IS NULL OR reps<>floor(reps) OR reps NOT BETWEEN 100 AND 10000
 OR sz*reps>10000000 OR key_value IS NULL OR key_value<>floor(key_value) OR key_value NOT BETWEEN 0 AND 2147483647
 THEN error('bootstrap: invalid size, repeats, seed or more than 10000000 draws') ELSE true END
), draws AS (
 SELECT n,salt,i//n AS replicate,1+i%n AS position_id FROM checked,range(n*(b+1)) r(i)
)
SELECT replicate,position_id,IF(replicate=0,position_id,1+(md5_number_lower(
 concat(salt,':',replicate,':',position_id))%n::UBIGINT)::BIGINT) AS subject_id FROM draws;
