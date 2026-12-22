-- 00_load.sql
-- Load the raw Criteo uplift CSV (gzipped) into a typed DuckDB table.
-- Run from the repo root:  duckdb data/criteo.duckdb < sql/00_load.sql

CREATE OR REPLACE TABLE criteo AS
SELECT
    f0::DOUBLE  AS f0,  f1::DOUBLE  AS f1,  f2::DOUBLE  AS f2,  f3::DOUBLE  AS f3,
    f4::DOUBLE  AS f4,  f5::DOUBLE  AS f5,  f6::DOUBLE  AS f6,  f7::DOUBLE  AS f7,
    f8::DOUBLE  AS f8,  f9::DOUBLE  AS f9,  f10::DOUBLE AS f10, f11::DOUBLE AS f11,
    treatment::TINYINT  AS treatment,
    conversion::TINYINT AS conversion,
    visit::TINYINT      AS visit,
    exposure::TINYINT   AS exposure
FROM read_csv('data/raw/criteo-research-uplift-v2.1.csv.gz', header = true);
