-- 06_segments.sql
-- Exploratory segments: outcome rates by arm within quintile buckets of each feature f0 to f11.
--
-- Why CUME_DIST and not NTILE: most features are heavily tied (one value covers 52% to 99% of users
-- for 10 of 12 features). NTILE(5) cuts at exact row counts, so it would split identical feature values
-- across different buckets by arbitrary row order. CUME_DIST gives tied rows the same value, so a bucket
-- is always a range of feature values. Buckets become uneven, and a feature dominated by one value
-- can collapse into one or two buckets; that is reported, not hidden.
-- Buckets are cut on the pooled population (both arms), which is valid because features are pre treatment.

WITH long AS (
    UNPIVOT (SELECT treatment, visit, conversion, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11 FROM criteo)
    ON f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11
    INTO NAME feature VALUE x
),
bucketed AS (
    SELECT
        feature, x, treatment, visit, conversion,
        CAST(CEIL(CUME_DIST() OVER (PARTITION BY feature ORDER BY x) * 5) AS INTEGER) AS bucket
    FROM long
),
agg AS (
    SELECT
        feature,
        bucket,
        MIN(x) AS x_min,
        MAX(x) AS x_max,
        COUNT(*) FILTER (WHERE treatment = 1)            AS n_t,
        COUNT(*) FILTER (WHERE treatment = 0)            AS n_c,
        SUM(visit) FILTER (WHERE treatment = 1)          AS visits_t,
        SUM(visit) FILTER (WHERE treatment = 0)          AS visits_c,
        SUM(conversion) FILTER (WHERE treatment = 1)     AS conv_t,
        SUM(conversion) FILTER (WHERE treatment = 0)     AS conv_c
    FROM bucketed
    GROUP BY feature, bucket
)
SELECT
    *,
    ROUND((n_t + n_c) / SUM(n_t + n_c) OVER (PARTITION BY feature), 4) AS share_of_users,
    COUNT(*) OVER (PARTITION BY feature)                               AS n_buckets_for_feature
FROM agg
ORDER BY CAST(SUBSTR(feature, 2) AS INTEGER), bucket;
