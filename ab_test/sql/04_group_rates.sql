-- 04_group_rates.sql
-- Outcome rates by randomized arm (intent to treat). Groups are defined by treatment, never by exposure.
-- Read this only after 02 (SRM) and 03 (balance) pass.

WITH by_arm AS (
    SELECT
        treatment,
        COUNT(*)        AS n_users,
        SUM(visit)      AS n_visits,
        SUM(conversion) AS n_conversions,
        SUM(exposure)   AS n_exposed
    FROM criteo
    GROUP BY treatment
)
SELECT
    treatment,
    n_users,
    n_visits,
    n_conversions,
    n_exposed,
    ROUND(n_visits      / n_users, 6) AS visit_rate,
    ROUND(n_conversions / n_users, 6) AS conversion_rate,
    ROUND(n_exposed     / n_users, 6) AS exposure_rate
FROM by_arm
ORDER BY treatment DESC;
