-- QUERY 1: Count subscribers in each city
SELECT
    city,
    COUNT(*) AS total_subscribers
FROM subscribers
GROUP BY city
ORDER BY total_subscribers DESC;


-- QUERY 2: Calculate total successful recharge amount
SELECT
    SUM(amount_inr) AS total_successful_recharge
FROM recharges
WHERE status = 'success';


-- QUERY 3: Find churn rate for each subscription plan
SELECT
    p.plan_name,
    COUNT(s.subscriber_id) AS total_subscribers,
    SUM(s.churned) AS churned_subscribers,
    ROUND(AVG(s.churned) * 100, 2) AS churn_rate_percentage
FROM subscribers s
JOIN plans p
    ON s.plan_id = p.plan_id
GROUP BY p.plan_name
ORDER BY churn_rate_percentage DESC;


-- QUERY 4: Find subscribers with high support calls
SELECT
    subscriber_id,
    city,
    support_calls_90d,
    monthly_recharge_inr,
    churned
FROM subscribers
WHERE support_calls_90d >= 4
ORDER BY support_calls_90d DESC;