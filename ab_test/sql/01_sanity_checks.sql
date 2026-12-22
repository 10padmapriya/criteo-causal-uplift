-- 01_sanity_checks.sql
-- Session 1 "done when": row count = 13,979,592 and overall rates match the published figures.
-- These are pooled (not by group) on purpose: group comparisons wait for the SRM and balance checks.

WITH base AS (
    SELECT * FROM criteo
),
nulls AS (
    SELECT
        COUNT(*) FILTER (WHERE treatment IS NULL OR visit IS NULL
                         OR conversion IS NULL OR exposure IS NULL) AS rows_with_null_flags
    FROM base
)
SELECT
    COUNT(*)                         AS n_rows,
    COUNT(*) = 13979592              AS row_count_matches,
    ROUND(AVG(treatment), 4)         AS treated_share,     -- expect ~0.85
    ROUND(AVG(visit), 4)             AS visit_rate,        -- expect ~0.0470
    ROUND(AVG(conversion), 5)        AS conversion_rate,   -- expect ~0.00292
    ROUND(AVG(exposure), 4)          AS exposure_rate,
    -- exposure should never happen in control; anything > 0 is a data problem
    COUNT(*) FILTER (WHERE treatment = 0 AND exposure = 1) AS control_exposed_rows,
    -- conversion without a visit would be odd; count it rather than assume
    COUNT(*) FILTER (WHERE conversion = 1 AND visit = 0)  AS convert_without_visit,
    ANY_VALUE(n.rows_with_null_flags) AS rows_with_null_flags
FROM base, nulls n;
