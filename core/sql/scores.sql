-- The score tables of the projects in one long table, built by core.results_db.connect().
--
--   project    stage/project, e.g. maps/multisensor
--   file       the CSV under results/, e.g. events_25/pooled_map_scores.csv
--   network    openmrg | openrainer | openmesh | netherlands | synthetic
--   reference  what the estimate is scored against (radar, gauges, mrms, asos, target, ...)
--   method     the estimate: a map, a retrieval, a product, a forecast
--   scope      the subset, as the project writes it (cells, gauges, region, ...); NULL when
--              the table scores one sample only
--   event      the storm, for per-event tables (NULL when pooled), as the project names it
--   event_start  its start hour, parsed from the name: join `events` on network + event_start
--   lead_min   forecast lead time, nowcasting only
--   metric     lower case, as the project names it: nrmse, rmse, corr, csi, csi_1, fss_10km, ...
--   value      the number, as published
--
-- The radar-adjustment intercomparison names Pearson correlation `pcc` and its gauge-hour
-- count `n_pairs`; they appear here as `corr` and `n`. Its `pbias` is in percent, unlike
-- `rel_bias` (a fraction) elsewhere. Nowcast counts (`n_issues`, `n_forecasts`) are `n`.
--
-- How the file is read: each block below starts with `-- @block <glob>` and is repeated for
-- every result view matching one of the globs, with {view}, {project} and {file} filled in. The
-- blocks are joined with UNION ALL BY NAME, so a block lists only the columns it has, and
-- unpivoted once; NULL values are dropped. {std} is the set of score columns that most
-- projects share (n, coverage, mean_ref, mean_est, bias, rel_bias, mae, rmse, nrmse, corr,
-- pod, far, csi). The `always` block is added once: it fixes the key columns and their
-- types, whichever result files are on disk.

CREATE OR REPLACE VIEW scores AS
SELECT project, file, network, reference, method, scope, event,
       event_start(event) AS event_start, lead_min::INTEGER AS lead_min, lower(metric) AS metric, value
FROM (
    UNPIVOT (SELECT * FROM ({blocks}))
    ON COLUMNS(* EXCLUDE (project, file, network, reference, method, scope, event, lead_min))
    INTO NAME metric VALUE value
)

-- @blocks

-- @block always
SELECT NULL::VARCHAR AS project, NULL::VARCHAR AS file, NULL::VARCHAR AS network,
       NULL::VARCHAR AS reference, NULL::VARCHAR AS method, NULL::VARCHAR AS scope,
       NULL::VARCHAR AS event, NULL::INTEGER AS lead_min, NULL::DOUBLE AS n
WHERE false

-- maps/multisensor: links, gauges and radar on one grid, three networks ----------------

-- @block maps_multisensor*pooled_map_scores
SELECT '{project}' AS project, '{file}' AS file, network, reference, estimate AS method,
       'cells ' || cells AS scope, COLUMNS({std})::DOUBLE
FROM {view}

-- @block maps_multisensor*pooled_point_scores
SELECT '{project}' AS project, '{file}' AS file, network, "check" AS reference,
       estimate AS method, subset AS scope, COLUMNS({std})::DOUBLE
FROM {view}

-- @block maps_multisensor*event_scores
SELECT '{project}' AS project, '{file}' AS file, network, reference, estimate AS method,
       coalesce('cells <= ' || near_km || ' km of a link', 'all cells') AS scope, event,
       COLUMNS({std})::DOUBLE
FROM {view}

-- @block maps_multisensor*link_scores
SELECT '{project}' AS project, '{file}' AS file, network, reference, method,
       'along the links' AS scope, event, COLUMNS({std})::DOUBLE
FROM {view}

-- @block maps_multisensor_merging_ranking_*
SELECT '{project}' AS project, '{file}' AS file,
       regexp_extract('{file}', 'ranking_([a-z]+)_', 1) AS network,
       regexp_extract('{file}', '(heldout|independent)_gauges', 1) || ' gauges' AS reference,
       product AS method,
       CASE WHEN '{file}' LIKE '%le5_km%' THEN 'gauges <= 5 km of a link' ELSE 'all gauges' END
           AS scope,
       COLUMNS({std})::DOUBLE, median_event_nrmse::DOUBLE AS median_event_nrmse,
       event_wins::DOUBLE AS event_wins
FROM {view}

-- @block maps_multisensor_merging_scores_per_event
SELECT '{project}' AS project, '{file}' AS file, network, 'gauges' AS reference,
       product AS method, 'family ' || family AS scope, event,
       COLUMNS('^(n|rel_bias|nrmse|corr|csi)$')::DOUBLE
FROM {view}

-- maps/nyc: New York link maps against MRMS ---------------------------------------------

-- @block maps_nyc_study_pooled_scores maps_nyc_all_events_pooled_scores
SELECT '{project}' AS project, '{file}' AS file, 'openmesh' AS network, 'mrms' AS reference,
       method,
       ptype || ', ' || link_set || CASE WHEN near THEN ', cells <= 2 km of a link' ELSE '' END
           AS scope,
       COLUMNS({std})::DOUBLE
FROM {view}

-- @block maps_nyc_study_sensor_pooled_scores
SELECT '{project}' AS project, '{file}' AS file, 'openmesh' AS network, reference,
       estimate AS method, ptype AS scope, COLUMNS({std})::DOUBLE
FROM {view}

-- @block maps_nyc_study_sensor_event_scores
SELECT '{project}' AS project, '{file}' AS file, 'openmesh' AS network, reference,
       estimate AS method, ptype AS scope, event, COLUMNS({std})::DOUBLE
FROM {view}

-- @block maps_nyc_study_event_scores
SELECT '{project}' AS project, '{file}' AS file, 'openmesh' AS network, 'mrms' AS reference,
       method, ptype || ', ' || link_set AS scope, event, COLUMNS({std})::DOUBLE
FROM {view}

-- @block maps_nyc_study_asos_point_scores
SELECT '{project}' AS project, '{file}' AS file, 'openmesh' AS network, 'asos' AS reference,
       map AS method, ptype AS scope, COLUMNS({std})::DOUBLE
FROM {view}

-- @block maps_nyc_study_link_scores
SELECT '{project}' AS project, '{file}' AS file, 'openmesh' AS network, 'mrms' AS reference,
       method, ptype || ', ' || link_set || ', link ' || link AS scope, event,
       COLUMNS({std})::DOUBLE
FROM {view}

-- maps/radar_adjustment: the OpenSense radar-adjustment intercomparison -------------------

-- @block maps_radar_adjustment_scores
SELECT '{project}' AS project, '{file}' AS file, network, 'gauges' AS reference,
       product AS method, version || ', ' || checks AS scope,
       pcc::DOUBLE AS corr, n_pairs::DOUBLE AS n, COLUMNS('^(cv|rmse|mae|pbias)$')::DOUBLE
FROM {view}

-- @block maps_radar_adjustment_scores_by_distance
SELECT '{project}' AS project, '{file}' AS file, network, 'gauges' AS reference,
       product AS method, version || ', ' || checks || ', gauges ' || band AS scope,
       pcc::DOUBLE AS corr, n_pairs::DOUBLE AS n, COLUMNS('^(cv|rmse|mae|pbias)$')::DOUBLE
FROM {view}

-- @block maps_radar_adjustment_scores_by_intensity
SELECT '{project}' AS project, '{file}' AS file, network, 'gauges' AS reference,
       product AS method, version || ', ' || checks || ', gauge value ' || class AS scope,
       pcc::DOUBLE AS corr, n_pairs::DOUBLE AS n, COLUMNS('^(cv|rmse|mae|pbias)$')::DOUBLE
FROM {view}

-- @block maps_radar_adjustment_newyork_asos
SELECT '{project}' AS project, '{file}' AS file, 'openmesh' AS network, 'asos' AS reference,
       product AS method, pcc::DOUBLE AS corr, n_pairs::DOUBLE AS n,
       COLUMNS('^(cv|rmse|mae|pbias)$')::DOUBLE
FROM {view}

-- maps/wet_area and maps/link_weights: retrieval x map ------------------------------------

-- @block maps_wet_area_real
SELECT '{project}' AS project, '{file}' AS file, network, reference,
       retrieval || ' + ' || map AS method, event,
       COLUMNS('^(n|nrmse|corr|rel_bias|pod|far|csi|war_ratio|peak_ratio)$')::DOUBLE
FROM {view}

-- @block maps_wet_area_summary_real
SELECT '{project}' AS project, '{file}' AS file, network, reference,
       retrieval || ' + ' || map AS method,
       COLUMNS('^(nrmse|corr|rel_bias|far|csi|war_ratio|peak_ratio)$')::DOUBLE
FROM {view}

-- @block maps_wet_area_synthetic
SELECT '{project}' AS project, '{file}' AS file, 'synthetic' AS network, 'truth' AS reference,
       map AS method, model || ', ' || n_links || ' links' AS scope, 'case ' || "case" AS event,
       COLUMNS('^(n|nrmse|corr|rel_bias|pod|far|csi|war_ratio|peak_ratio)$')::DOUBLE
FROM {view}

-- @block maps_link_weights_test_scores
SELECT '{project}' AS project, '{file}' AS file, network, reference,
       retrieval || ' + ' || map AS method, event,
       COLUMNS('^(n|nrmse|corr|rel_bias|csi|short_share)$')::DOUBLE
FROM {view}

-- @block maps_link_weights_summary
SELECT '{project}' AS project, '{file}' AS file, network, reference,
       retrieval || ' + ' || map AS method, COLUMNS('^(nrmse|corr|rel_bias|csi)$')::DOUBLE
FROM {view}

-- maps/netherlands: the Dutch network against KNMI gauges --------------------------------

-- @block maps_netherlands_map_level
SELECT '{project}' AS project, '{file}' AS file, 'netherlands' AS network,
       'knmi gauges' AS reference, map AS method, scale AS scope,
       COLUMNS('^(n|mean_ref|mean_est|rel_bias|nrmse|cv|corr|r2|pod|far|csi)$')::DOUBLE
FROM {view}

-- @block maps_netherlands_path_level
SELECT '{project}' AS project, '{file}' AS file, 'netherlands' AS network,
       'knmi gauges' AS reference, 'link path' AS method, scale || ', ' || pairs_used AS scope,
       COLUMNS('^(n|mean_ref|mean_est|rel_bias|nrmse|cv|corr|r2|pod|far|csi)$')::DOUBLE
FROM {view}

-- retrieval/rnn_three_networks: two-step RNN vs the power law ------------------------------

-- @block retrieval_rnn_three_networks_*_scores
SELECT '{project}' AS project, '{file}' AS file, network, reference, method,
       sample AS scope, COLUMNS({std})::DOUBLE
FROM {view}

-- nowcasting/multisensor: physics and learned nowcasts -----------------------------------

-- @block nowcasting_multisensor_scores_*
SELECT '{project}' AS project, '{file}' AS file, network, 'radar' AS reference,
       forecast AS method, region AS scope, lead_min, n_issues::DOUBLE AS n,
       COLUMNS('^(CSI|POD|FAR|FSS)_|^(MAE|RMSE|bias|corr)$')::DOUBLE
FROM {view}

-- @block nowcasting_multisensor_gauges_*
SELECT '{project}' AS project, '{file}' AS file, network, 'gauges' AS reference,
       forecast AS method, what AS scope, COLUMNS('^(n|RMSE|corr|bias)$')::DOUBLE
FROM {view}

-- @block nowcasting_multisensor_crps_*
SELECT '{project}' AS project, '{file}' AS file, network,
       CASE WHEN "where" = 'gauges' THEN 'gauges' ELSE 'radar' END AS reference,
       product AS method, "where" AS scope, lead_min, CRPS::DOUBLE AS crps
FROM {view}

-- nowcasting/pysteps: the OpenSense pysteps session ----------------------------------------

-- @block nowcasting_pysteps_scores_deterministic
SELECT '{project}' AS project, '{file}' AS file, network, reference,
       product || ' / ' || method AS method, lead_min, n_forecasts::DOUBLE AS n,
       COLUMNS('^(POD|FAR|CSI|ETS|BIAS|FSS|SAL)_|^(ME|MAE|RMSE|corr)$')::DOUBLE
FROM {view}

-- @block nowcasting_pysteps_scores_ensemble
SELECT '{project}' AS project, '{file}' AS file, network, reference,
       product || ' / ' || method AS method, lead_min, n_forecasts::DOUBLE AS n,
       COLUMNS('^(CRPS|ROC_area)$|^ensmean_')::DOUBLE
FROM {view}

-- @block nowcasting_pysteps_scores_motion_methods
SELECT '{project}' AS project, '{file}' AS file, network, 'radar' AS reference,
       'motion ' || motion AS method, lead_min, n_forecasts::DOUBLE AS n,
       COLUMNS('^(POD|FAR|CSI|ETS|BIAS|FSS)_|^(ME|MAE|RMSE|corr)$')::DOUBLE
FROM {view}
