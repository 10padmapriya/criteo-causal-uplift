-- 03_covariate_balance.sql
-- Covariate balance: standardized mean difference (SMD) of each pre treatment feature f0 to f11.
-- SMD = (mean_treated - mean_control) / sqrt((var_treated + var_control) / 2)
-- Rule of thumb: |SMD| > 0.1 is flagged as imbalance. With 14M rows, p values are useless here
-- (tiny differences are "significant"), which is why balance is judged on SMD, a scale free effect size.

WITH long AS (
    -- reshape 12 feature columns into (feature, value) rows
    UNPIVOT (SELECT treatment, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11 FROM criteo)
    ON f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11
    INTO NAME feature VALUE x
),
by_arm AS (
    SELECT
        feature,
        treatment,
        AVG(x)      AS mean_x,
        VAR_SAMP(x) AS var_x
    FROM long
    GROUP BY feature, treatment
),
wide AS (
    SELECT
        feature,
        MAX(mean_x) FILTER (WHERE treatment = 1) AS mean_t,
        MAX(mean_x) FILTER (WHERE treatment = 0) AS mean_c,
        MAX(var_x)  FILTER (WHERE treatment = 1) AS var_t,
        MAX(var_x)  FILTER (WHERE treatment = 0) AS var_c
    FROM by_arm
    GROUP BY feature
)
SELECT
    feature,
    ROUND(mean_t, 4) AS mean_treated,
    ROUND(mean_c, 4) AS mean_control,
    ROUND((mean_t - mean_c) / SQRT((var_t + var_c) / 2), 4)            AS smd,
    ABS((mean_t - mean_c) / SQRT((var_t + var_c) / 2)) > 0.1           AS flagged,
    ROUND(var_t / var_c, 3)                                            AS variance_ratio
FROM wide
ORDER BY CAST(SUBSTR(feature, 2) AS INTEGER);
