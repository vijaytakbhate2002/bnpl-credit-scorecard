-- ## A1. SQL, data extraction and aggregation

-- Write SQL (any dialect, Postgres or MySQL) for the following. Paste the queries in your notebook or deck. Assume the tables below.
-- <br><br>
-- -- applications(application_id, booked_ts, ticket_amount,
-- --   merchant_id, mcc_category, bureau_score, device_id, ...)
-- -- repayments(application_id, instalment_no, due_date,
-- --   paid_date, due_amount, paid_amount)


-- 1.	Return, per merchant category (mcc_category), the total booked volume, the approval-weighted average ticket[AT2.1], the FPD rate, and the ever-90DPD rate, for loans booked in the last 6 months only.

SELECT
    app.mcc_category,
    -- Total booked volume
    SUM(app.ticket_amount) AS total_booked_volume,
    -- Average ticket among approved applications
    SUM(
        CASE
            WHEN app.approved_flag = 1
            THEN app.ticket_amount
            ELSE 0
        END
    ) * 1.0
    /
    NULLIF(
        SUM(
            CASE
                WHEN app.approved_flag = 1 THEN 1
                ELSE 0
            END
        ), 0
    ) AS approval_weighted_avg_ticket,
    -- FPD rate
    SUM(app.fpd_flag) * 1.0
    /
    NULLIF(COUNT(app.fpd_flag), 0) AS fpd_rate,
    -- Ever 90 DPD rate
    SUM(app.ever_90dpd_flag) * 1.0
    /
    NULLIF(COUNT(app.ever_90dpd_flag), 0) AS ever_90dpd_rate
FROM applications app
WHERE app.booked_ts >=
      DATE_SUB(CURRENT_DATE(), INTERVAL 6 MONTH)
GROUP BY app.mcc_category
ORDER BY total_booked_volume DESC;


-- 2.	Identify velocity-fraud candidates: device_id values that appear on 5 or more applications within any rolling 24-hour window. Return device_id, the application count, and the distinct customer count.

SELECT 
    a.device_id, 
    a.window_end_ts, 
    COUNT(b.application_id) AS application_count, 
    COUNT(DISTINCT b.customer_id) AS distinct_customer_count
FROM applications as a 
JOIN applications as b 
    ON a.device_id = b.device_id
    AND b.booked_ts >= a.booked_ts - INTERVAL 24 HOUR 
    AND b.booked_ts <= a.booked_ts
GROUP BY 
    a.device_id, 
    a.booked_ts
HAVING COUNT(b.application_id) >= 5
ORDER BY 
    a.device_id, 
    a.booked_ts;


-- 3.	Produce a monthly vintage table: for each booking month, the cumulative ever-90DPD rate at 30, 60, and 90 days on book. Window functions are expected.

WITH LOAN_VINTAGE AS (
    SELECT 
        application_id, 
        DATE_TRUNC('month', booked_ts) AS booking_month, 
        booked_ts, 
        ever_90dpd_flag,
        -- total days on book 
        CURRENT_DATE - booked_ts::date AS days_on_book
    FROM applications
)

VINTAGE_METRICS AS (
    SELECT 
        COUNT(application_id) AS TOTAL_LOANS,
        -- rate ever 90 at 30 days
        SUM(
            CASE WHEN days_on_book >= 30 AND ever_90dpd_flag = 1 THEN 1 
            ELSE 0 
            END
        ) * 1.0 
        / 
        NULLIF(
            SUM(CASE WHEN days_on_book >= 30 THEN 1 ELSE 0 END), 
            0
        ) AS EVER_90_DPD_30_RATE,

        -- rate ever 90 at 60 days
        SUM(
            CASE WHEN days_on_book >= 60 AND ever_90dpd_flag = 1 THEN 1 
            ELSE 0 
            END
        ) * 1.0 
        / 
        NULLIF(
            SUM(CASE WHEN days_on_book >= 60 THEN 1 ELSE 0 END), 
            0
        ) AS EVER_90_DPD_60_RATE,

        -- rate ever 90 at 90 days
        SUM(
            CASE WHEN days_on_book >= 90 AND ever_90dpd_flag = 1 THEN 1 
            ELSE 0 
            END
        ) * 1.0 
        / 
        NULLIF(
            SUM(CASE WHEN days_on_book >= 90 THEN 1 ELSE 0 END), 
            0
        ) AS EVER_90_DPD_90_RATE,

    FROM LOAN_VINTAGE
    GROUP BY booking_month
)
SELECT * 
FROM VINTAGE_METRICS
GROUP BY booking_month