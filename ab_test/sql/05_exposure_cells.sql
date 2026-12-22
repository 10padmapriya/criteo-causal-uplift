-- 05_exposure_cells.sql
-- User counts by (arm, exposure) with visits and conversions.
-- Used for the effect on the exposed: resampling treated users is a multinomial draw over
-- (exposure, outcome) cells, so the bootstrap keeps the exposure/outcome correlation.

SELECT
    treatment,
    exposure,
    COUNT(*)        AS n_users,
    SUM(visit)      AS n_visits,
    SUM(conversion) AS n_conversions,
    -- per cell 2x2 counts so the bootstrap can rebuild each outcome's cells
    COUNT(*) FILTER (WHERE visit = 0)      AS n_no_visit,
    COUNT(*) FILTER (WHERE conversion = 0) AS n_no_conversion
FROM criteo
GROUP BY treatment, exposure
ORDER BY treatment DESC, exposure DESC;
