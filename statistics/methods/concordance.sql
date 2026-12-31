-- Independent subjects. Exact ties. Higher scores imply earlier events by default.
CREATE OR REPLACE TEMP MACRO ml_stat_harrell_c(durations,statuses,scores,score_direction := 'risk') AS TABLE
WITH result AS MATERIALIZED (
 SELECT ml_concordance(json_object('time',durations,'event',statuses,'score',scores,
 'direction',score_direction)::VARCHAR)::JSON::STRUCT(n BIGINT,direction VARCHAR,
 concordant BIGINT,discordant BIGINT,tied_score BIGINT,tied_time BIGINT,tied_both BIGINT,
 comparable BIGINT,c_index DOUBLE,se DOUBLE) AS metrics
)
SELECT metrics.* FROM result;
