-- 07_exposure_trap_rates.sql
-- The exposure trap: comparing users who saw an ad with users who did not.
-- Exposure is decided after assignment (by the ad auction, user activity, etc.), so exposed users
-- are a selected, more active group. Comparing them with anyone else mixes the ad effect with that selection.

WITH groups AS (
    SELECT
        CASE
            WHEN treatment = 0 THEN 'control'
            WHEN exposure  = 1 THEN 'treated_exposed'
            ELSE                    'treated_unexposed'
        END AS grp,
        visit, conversion
    FROM criteo
)
SELECT
    grp,
    COUNT(*)                         AS n_users,
    SUM(visit)                       AS n_visits,
    SUM(conversion)                  AS n_conversions,
    ROUND(AVG(visit), 6)             AS visit_rate,
    ROUND(AVG(conversion), 6)        AS conversion_rate
FROM groups
GROUP BY grp
ORDER BY grp;
