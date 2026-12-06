-- Q1 revenue by plan
SELECT p.plan_name, SUM(r.amount_inr) revenue_inr, AVG(r.amount_inr) avg_recharge_inr, COUNT(DISTINCT r.subscriber_id) subscribers FROM recharges r INNER JOIN subscribers s USING(subscriber_id) INNER JOIN plans p USING(plan_id) WHERE r.status='success' GROUP BY p.plan_name ORDER BY revenue_inr DESC;

-- Q2 subscribers who never successfully recharged
SELECT s.subscriber_id,s.tenure_months FROM subscribers s LEFT JOIN (SELECT DISTINCT subscriber_id FROM recharges WHERE status='success') r USING(subscriber_id) WHERE r.subscriber_id IS NULL;

-- Q3 ranking within city
WITH spend AS (SELECT s.subscriber_id,s.city,SUM(r.amount_inr) total FROM subscribers s JOIN recharges r USING(subscriber_id) WHERE r.status='success' GROUP BY s.subscriber_id,s.city) SELECT subscriber_id,city,total,RANK() OVER(PARTITION BY city ORDER BY total DESC) rnk,DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) dense_rnk,ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC,subscriber_id) row_num FROM spend ORDER BY city,total DESC,subscriber_id;

-- Q4 running total for TP00010
SELECT recharge_id,recharge_date,amount_inr,SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) running_total FROM recharges WHERE subscriber_id='TP00010' AND status='success' ORDER BY recharge_date,recharge_id;
