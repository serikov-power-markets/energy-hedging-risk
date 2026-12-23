-- Own book against the statement of the clearing member, one row per day, commodity and delivery month.
-- Tolerances: 0.5 MWh, 0.005 EUR, and 1 EUR plus 0.005 EUR per MWh for the variation margin.
CREATE OR REPLACE TABLE margin_breaks AS
WITH st AS (
    SELECT day, commodity, delivery, count(*) AS n, min(mwh) AS mwh, min(price) AS price, min(margin) AS margin
    FROM statement GROUP BY ALL
), j AS (
    SELECT coalesce(b.day, s.day) AS day, coalesce(b.commodity, s.commodity) AS commodity, coalesce(b.delivery, s.delivery) AS delivery,
           b.mwh AS own_mwh, s.mwh AS their_mwh, b.price AS own_price, s.price AS their_price, b.margin AS own_margin, s.margin AS their_margin, s.n
    FROM book b FULL OUTER JOIN st s USING (day, commodity, delivery)
)
SELECT *,
       CASE WHEN their_mwh IS NULL THEN 'missing in statement'
            WHEN own_mwh IS NULL THEN 'missing in own book'
            WHEN n > 1 THEN 'reported twice'
            WHEN abs(own_mwh + their_mwh) <= 0.5 AND abs(own_mwh) > 0.5 THEN 'opposite sign'
            WHEN abs(own_mwh - their_mwh) > 0.5 THEN 'different volume'
            WHEN abs(own_price - their_price) > 0.0051 THEN 'different price'
            WHEN abs(own_margin - their_margin) > 1 + 0.0051 * abs(own_mwh) THEN 'different margin' END AS break
FROM j WHERE break IS NOT NULL ORDER BY day, commodity, delivery;
