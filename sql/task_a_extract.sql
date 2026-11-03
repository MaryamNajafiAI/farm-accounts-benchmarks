/* =====================================================================
   Task A extract: one row per farm with a full-year main farm book in 2023 and in 2024
   ---------------------------------------------------------------------
   Reads the analytics database described in the paper (schema mart: the client-and-book panel farm_year and the
   monthly panels farm_month and farm_month_category). Columns a_* describe the 2023 book (and the 2022 book),
   n_* the first months of the 2024 book (nowcast only); a_target_income_2024 is the target.
   Run with sqlcmd (-W -s"|") and append the output to data/benchmark_extract.txt, for example:
     sqlcmd -d FARM_ANALYTICS -W -s"|" -i sql/task_a_extract.sql >  data/benchmark_extract.txt
     sqlcmd -d FARM_ANALYTICS -W -s"|" -i sql/task_b_extract.sql >> data/benchmark_extract.txt
   ===================================================================== */
USE FARM_ANALYTICS;
GO
SET NOCOUNT ON;

WITH farm_book AS (SELECT * FROM mart.farm_year
                   WHERE book_role = 'main' AND coverage = 'full year'
                     AND business_mix IN ('farm only', 'farm and other business') AND payments_incomplete = 0
                     AND client_code_issue IS NULL),   -- the client code may have passed to another client
     y22 AS (SELECT * FROM farm_book WHERE book_yr = 2022),
     y23 AS (SELECT * FROM farm_book WHERE book_yr = 2023),
     y24 AS (SELECT * FROM farm_book WHERE book_yr = 2024),
     cat AS (SELECT fmc.book_id,
                    SUM(CASE WHEN fmc.category = 'Dairy (milk and dairy stock)' THEN fmc.farm_income ELSE 0 END) AS inc_dairy,
                    SUM(CASE WHEN fmc.category = 'Livestock (cattle, sheep, pigs, poultry, other)' THEN fmc.farm_income ELSE 0 END) AS inc_livestock,
                    SUM(CASE WHEN fmc.category = 'Grants, subsidies and other farm income' THEN fmc.farm_income ELSE 0 END) AS inc_grants,
                    SUM(CASE WHEN fmc.category = 'Crops and horticulture' THEN fmc.farm_income ELSE 0 END) AS inc_crops,
                    SUM(fmc.other_business_income) AS inc_other_business,
                    SUM(CASE WHEN fmc.category = 'Feed' THEN fmc.farm_expenditure ELSE 0 END) AS exp_feed,
                    SUM(CASE WHEN fmc.category = 'Fertiliser, lime and manure' THEN fmc.farm_expenditure ELSE 0 END) AS exp_fertiliser,
                    SUM(CASE WHEN fmc.category = 'Livestock (cattle, sheep, pigs, poultry, other)' THEN fmc.farm_expenditure ELSE 0 END) AS exp_livestock,
                    SUM(CASE WHEN fmc.category = 'Overheads' THEN fmc.farm_expenditure ELSE 0 END) AS exp_overheads,
                    SUM(CASE WHEN fmc.category = 'Farm supplies and direct costs' THEN fmc.farm_expenditure ELSE 0 END) AS exp_supplies
             FROM mart.farm_month_category fmc JOIN y23 ON y23.book_id = fmc.book_id GROUP BY fmc.book_id),
     -- income by quarter of the 2023 book year (months counted from the book's start)
     q23 AS (SELECT fm.book_id,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) BETWEEN 0 AND 2 THEN fm.farm_income ELSE 0 END) AS q1,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) BETWEEN 3 AND 5 THEN fm.farm_income ELSE 0 END) AS q2,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) BETWEEN 6 AND 8 THEN fm.farm_income ELSE 0 END) AS q3,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) BETWEEN 9 AND 11 THEN fm.farm_income ELSE 0 END) AS q4,
                    COUNT(DISTINCT CASE WHEN fm.farm_income <> 0 THEN fm.month_start END) AS months_with_income,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) = 0 THEN fm.farm_income ELSE 0 END) AS m01,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) = 1 THEN fm.farm_income ELSE 0 END) AS m02,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) = 2 THEN fm.farm_income ELSE 0 END) AS m03,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) = 3 THEN fm.farm_income ELSE 0 END) AS m04,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) = 4 THEN fm.farm_income ELSE 0 END) AS m05,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) = 5 THEN fm.farm_income ELSE 0 END) AS m06,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) = 6 THEN fm.farm_income ELSE 0 END) AS m07,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) = 7 THEN fm.farm_income ELSE 0 END) AS m08,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) = 8 THEN fm.farm_income ELSE 0 END) AS m09,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) = 9 THEN fm.farm_income ELSE 0 END) AS m10,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) = 10 THEN fm.farm_income ELSE 0 END) AS m11,
                    SUM(CASE WHEN DATEDIFF(month, y23.book_start, fm.month_start) = 11 THEN fm.farm_income ELSE 0 END) AS m12
             FROM mart.farm_month fm JOIN y23 ON y23.book_id = fm.book_id GROUP BY fm.book_id),
     -- nowcasting only: the first months of the 2024 book
     m24 AS (SELECT fm.book_id,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) BETWEEN 0 AND 2 THEN fm.farm_income ELSE 0 END) AS inc_m3,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) BETWEEN 0 AND 5 THEN fm.farm_income ELSE 0 END) AS inc_m6,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) BETWEEN 0 AND 5 THEN fm.farm_expenditure ELSE 0 END) AS exp_m6,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) BETWEEN 0 AND 8 THEN fm.farm_expenditure ELSE 0 END) AS exp_m9,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) = 0 THEN fm.farm_income ELSE 0 END) AS m01,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) = 1 THEN fm.farm_income ELSE 0 END) AS m02,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) = 2 THEN fm.farm_income ELSE 0 END) AS m03,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) = 3 THEN fm.farm_income ELSE 0 END) AS m04,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) = 4 THEN fm.farm_income ELSE 0 END) AS m05,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) = 5 THEN fm.farm_income ELSE 0 END) AS m06,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) = 6 THEN fm.farm_income ELSE 0 END) AS m07,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) = 7 THEN fm.farm_income ELSE 0 END) AS m08,
                    SUM(CASE WHEN DATEDIFF(month, y24.book_start, fm.month_start) = 8 THEN fm.farm_income ELSE 0 END) AS m09
             FROM mart.farm_month fm JOIN y24 ON y24.book_id = fm.book_id GROUP BY fm.book_id)
SELECT ISNULL(y23.main_enterprise, 'none') AS a_enterprise, y23.main_enterprise_share AS a_enterprise_share,
       MONTH(y23.book_start) AS a_start_month, y23.transactions AS a_transactions,
       y23.farm_income AS a_income, y23.farm_expenditure AS a_expenditure, y23.money_in AS a_money_in, y23.money_out AS a_money_out,
       y23.capital_net AS a_capital_net, y23.loan_net AS a_loan_net, y23.personal_income AS a_personal_income,
       y23.personal_spending AS a_personal_spending, y23.named_customers AS a_named_customers,
       ISNULL(y23.customer_concentration_hhi, 0) AS a_hhi, ISNULL(y23.top_customer_share_of_named_income, 0) AS a_top_customer_share,
       ISNULL(y23.top_supplier_share_of_named_spend, 0) AS a_top_supplier_share, y23.uncoded_amount AS a_uncoded_amount,
       ISNULL(cat.inc_dairy, 0) AS a_inc_dairy, ISNULL(cat.inc_livestock, 0) AS a_inc_livestock, ISNULL(cat.inc_grants, 0) AS a_inc_grants,
       ISNULL(cat.inc_crops, 0) AS a_inc_crops, ISNULL(cat.inc_other_business, 0) AS a_inc_other_business,
       ISNULL(cat.exp_feed, 0) AS a_exp_feed, ISNULL(cat.exp_fertiliser, 0) AS a_exp_fertiliser, ISNULL(cat.exp_livestock, 0) AS a_exp_livestock,
       ISNULL(cat.exp_overheads, 0) AS a_exp_overheads, ISNULL(cat.exp_supplies, 0) AS a_exp_supplies,
       ISNULL(q23.q1, 0) AS a_inc23_q1, ISNULL(q23.q2, 0) AS a_inc23_q2, ISNULL(q23.q3, 0) AS a_inc23_q3, ISNULL(q23.q4, 0) AS a_inc23_q4,
       ISNULL(q23.months_with_income, 0) AS a_months_with_income,
       y22.farm_income AS a_income_2022, y22.farm_expenditure AS a_expenditure_2022,          -- NULL: no full-year 2022 farm book
       ISNULL(m24.inc_m3, 0) AS n_inc24_m3, ISNULL(m24.inc_m6, 0) AS n_inc24_m6, ISNULL(m24.exp_m6, 0) AS n_exp24_m6,
       ISNULL(m24.exp_m9, 0) AS n_exp24_m9, ISNULL(q23.m01, 0) AS a_m23_01, ISNULL(q23.m02, 0) AS a_m23_02, ISNULL(q23.m03, 0) AS a_m23_03, ISNULL(q23.m04, 0) AS a_m23_04, ISNULL(q23.m05, 0) AS a_m23_05, ISNULL(q23.m06, 0) AS a_m23_06, ISNULL(q23.m07, 0) AS a_m23_07, ISNULL(q23.m08, 0) AS a_m23_08, ISNULL(q23.m09, 0) AS a_m23_09, ISNULL(q23.m10, 0) AS a_m23_10, ISNULL(q23.m11, 0) AS a_m23_11, ISNULL(q23.m12, 0) AS a_m23_12,
       ISNULL(m24.m01, 0) AS n_m24_01, ISNULL(m24.m02, 0) AS n_m24_02, ISNULL(m24.m03, 0) AS n_m24_03, ISNULL(m24.m04, 0) AS n_m24_04, ISNULL(m24.m05, 0) AS n_m24_05, ISNULL(m24.m06, 0) AS n_m24_06, ISNULL(m24.m07, 0) AS n_m24_07, ISNULL(m24.m08, 0) AS n_m24_08, ISNULL(m24.m09, 0) AS n_m24_09,
       y24.farm_income AS a_target_income_2024
FROM y23 JOIN y24 ON y24.farm_id = y23.farm_id
LEFT JOIN y22 ON y22.farm_id = y23.farm_id
LEFT JOIN cat ON cat.book_id = y23.book_id
LEFT JOIN q23 ON q23.book_id = y23.book_id
LEFT JOIN m24 ON m24.book_id = y24.book_id
ORDER BY y23.farm_id;   -- a fixed row order keeps the cross-validation folds the same from build to build
GO

