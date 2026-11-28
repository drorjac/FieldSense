-- The storm lists of the map projects in one table, built by core.results_db.connect().
--
--   project, file    where the list is
--   network          openmrg | openrainer | openmesh
--   event            the storm's name in that project's score tables (join on it)
--   start, "end"     UTC; NULL where the project lists names only
--   total_mm, peak_hourly_mm, duration_h   as the project computed them
--   ptype            precipitation type (New York: rain, snow, mix)
--   split            how the project uses the storm (train / test, selection / held out ...)
--
-- Same block format as scores.sql (`-- @block <globs>`), joined with UNION ALL BY NAME.

CREATE OR REPLACE VIEW events AS
SELECT project, file, network, event, start::TIMESTAMP AS start, "end"::TIMESTAMP AS "end",
       total_mm::DOUBLE AS total_mm, peak_hourly_mm::DOUBLE AS peak_hourly_mm,
       duration_h::DOUBLE AS duration_h, ptype, split
FROM ({blocks})

-- @blocks

-- @block maps_multisensor_events maps_multisensor_events_25_events maps_multisensor_merging_events
SELECT '{project}' AS project, '{file}' AS file, network, event_id AS event, start, "end",
       total_mm, peak_hourly_mm, duration_h
FROM {view}

-- @block maps_link_weights_events
SELECT '{project}' AS project, '{file}' AS file, network, event, split
FROM {view}

-- @block maps_nyc_study_events
SELECT '{project}' AS project, '{file}' AS file, 'openmesh' AS network, label AS event,
       start, "end", total_mm, ptype
FROM {view}

-- @block maps_nyc_all_events_event_table_selected
SELECT '{project}' AS project, '{file}' AS file, 'openmesh' AS network, label AS event,
       start, "end", total_mm, peak_hourly_mm, duration_h, ptype,
       sample AS split
FROM {view}
