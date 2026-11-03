/* =====================================================================
   Task B extract: bank-imported payments coded to a standard item, 2022 to 4 December 2025
   ---------------------------------------------------------------------
   The bank payments come from the source bookkeeping system. To keep the source schema private, the query reads
   a view source.bank_payments that the data holder maps onto it, with one row per payment:
     book_id, trans_date, record_no, amount, description (bank-statement text), item_code (the standard item the
     bookkeeper assigned; NULL if uncoded), software_code and software_list (the bookkeeping software's own
     suggestion and its list of candidates; empty if none), imported_from_statement (1/0), is_deleted (1/0).
   clean.books is the table of kept books of the curated ledger (book_id, farm_id, keep_scope).
   Sample: a 30% hash sample of clients, plus every client with a stored suggestion of the software;
   b_random_farm marks the 10% hash sample on which the test is evaluated.
   ===================================================================== */
USE FARM_CURATED;
GO
SET NOCOUNT ON;

WITH pred_farms AS (SELECT DISTINCT b.farm_id
                    FROM source.bank_payments x
                    JOIN clean.books b ON b.book_id = x.book_id AND b.keep_scope = 'all'
                    WHERE x.is_deleted = 0 AND ISNULL(x.software_code, '') <> '' AND x.item_code IS NOT NULL)
SELECT b.farm_id AS b_farm, CONVERT(char(10), x.trans_date, 23) AS b_date, x.record_no AS b_record,
       CAST(x.amount AS decimal(14, 2)) AS b_amount,
       LTRIM(RTRIM(REPLACE(REPLACE(REPLACE(REPLACE(ISNULL(x.description, ''), '|', ' '), CHAR(9), ' '), CHAR(10), ' '), CHAR(13), ' '))) AS b_desc,
       x.item_code AS b_item,
       ISNULL(x.software_code, '') AS b_pred_code, ISNULL(x.software_list, '') AS b_pred_list,
       CASE WHEN ABS(CHECKSUM(b.farm_id)) % 10 = 0 THEN 1 ELSE 0 END AS b_random_farm
FROM source.bank_payments x
JOIN clean.books b ON b.book_id = x.book_id AND b.keep_scope = 'all'
WHERE x.is_deleted = 0 AND x.imported_from_statement = 1 AND x.item_code IS NOT NULL
  AND x.trans_date >= '2022-01-01' AND x.trans_date <= '2025-12-04'
  AND (ABS(CHECKSUM(b.farm_id)) % 10 IN (0, 1, 2) OR b.farm_id IN (SELECT farm_id FROM pred_farms))
ORDER BY b.farm_id, x.trans_date, x.record_no
OPTION (HASH JOIN, MAXDOP 4);
GO
