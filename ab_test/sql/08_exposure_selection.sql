-- 08_exposure_selection.sql
-- Evidence that exposure is not random: within the treated arm, compare pre treatment features of
-- exposed vs unexposed users (SMD). Large SMDs mean exposed users were different before any ad was shown.

WITH long AS (
    UNPIVOT (SELECT exposure, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11 FROM criteo WHERE treatment = 1)
    ON f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11
    INTO NAME feature VALUE x
),
by_group AS (
    SELECT feature, exposure, AVG(x) AS mean_x, VAR_SAMP(x) AS var_x
    FROM long
    GROUP BY feature, exposure
),
wide AS (
    SELECT
        feature,
        MAX(mean_x) FILTER (WHERE exposure = 1) AS mean_exposed,
        MAX(mean_x) FILTER (WHERE exposure = 0) AS mean_unexposed,
        MAX(var_x)  FILTER (WHERE exposure = 1) AS var_e,
        MAX(var_x)  FILTER (WHERE exposure = 0) AS var_u
    FROM by_group
    GROUP BY feature
)
SELECT
    feature,
    ROUND(mean_exposed, 4)   AS mean_exposed,
    ROUND(mean_unexposed, 4) AS mean_unexposed,
    ROUND((mean_exposed - mean_unexposed) / SQRT((var_e + var_u) / 2), 4) AS smd
FROM wide
ORDER BY ABS(smd) DESC;
