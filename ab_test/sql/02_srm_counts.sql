-- 02_srm_counts.sql
-- Sample ratio mismatch inputs: observed vs expected users per arm under the intended 85/15 split.
-- The chi square statistic is computed here; the p value is computed in src/experiment.py (srm_test).

WITH observed AS (
    SELECT
        treatment,
        COUNT(*) AS n_observed
    FROM criteo
    GROUP BY treatment
),
intended AS (
    SELECT 1 AS treatment, 0.85 AS p_intended
    UNION ALL
    SELECT 0 AS treatment, 0.15 AS p_intended
),
joined AS (
    SELECT
        o.treatment,
        o.n_observed,
        i.p_intended,
        SUM(o.n_observed) OVER () * i.p_intended AS n_expected
    FROM observed o
    JOIN intended i USING (treatment)
)
SELECT
    treatment,
    n_observed,
    ROUND(n_expected, 1)                                          AS n_expected,
    ROUND(n_observed / SUM(n_observed) OVER (), 6)                AS observed_share,
    p_intended                                                    AS intended_share,
    ROUND(n_observed - n_expected, 1)                             AS diff,
    ROUND(POWER(n_observed - n_expected, 2) / n_expected, 4)      AS chi2_contribution,
    ROUND(SUM(POWER(n_observed - n_expected, 2) / n_expected) OVER (), 4) AS chi2_total
FROM joined
ORDER BY treatment DESC;
