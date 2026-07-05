
-- App User Behavior Segmentation SQL Queries
-- Database: app_user_segmentation

-- 1. High engagement users
SELECT user_id, age, gender, country, engagement_score, churn_risk_score, subscription_type
FROM user_behavior
WHERE cluster_name = 'High Engagement Users'
ORDER BY engagement_score DESC
LIMIT 100;

-- 2. Churn-risk users (low engagement / at-risk segment)
SELECT user_id, age, gender, country, engagement_score, churn_risk_score, days_since_last_login
FROM user_behavior
WHERE cluster_name = 'Low Engagement / At-Risk Users'
   OR churn_risk_score > 0.7
ORDER BY churn_risk_score DESC
LIMIT 100;

-- 3. Country-wise engagement
SELECT country,
       COUNT(*) AS total_users,
       ROUND(AVG(engagement_score), 2) AS avg_engagement,
       ROUND(AVG(churn_risk_score), 2) AS avg_churn_risk
FROM user_behavior
GROUP BY country
ORDER BY avg_engagement DESC;

-- 4. Subscription analysis
SELECT subscription_type,
       COUNT(*) AS user_count,
       ROUND(AVG(engagement_score), 2) AS avg_engagement,
       ROUND(AVG(sessions_per_week), 2) AS avg_sessions
FROM user_behavior
GROUP BY subscription_type
ORDER BY avg_engagement DESC;

-- 5. Device usage analysis
SELECT device_type,
       COUNT(*) AS user_count,
       ROUND(AVG(engagement_score), 2) AS avg_engagement,
       ROUND(AVG(avg_session_duration_min), 2) AS avg_session_duration
FROM user_behavior
GROUP BY device_type
ORDER BY avg_engagement DESC;

-- 6. Cluster distribution
SELECT cluster_name,
       COUNT(*) AS user_count,
       ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM user_behavior), 2) AS percentage
FROM user_behavior
GROUP BY cluster_name
ORDER BY user_count DESC;

-- 7. Marketing source analysis
SELECT marketing_source,
       COUNT(*) AS user_count,
       ROUND(AVG(engagement_score), 2) AS avg_engagement,
       ROUND(AVG(churn_risk_score), 2) AS avg_churn_risk
FROM user_behavior
GROUP BY marketing_source
ORDER BY avg_engagement DESC;

-- 8. User retention insights
SELECT cluster_name,
       ROUND(AVG(days_since_last_login), 2) AS avg_days_since_login,
       ROUND(AVG(sessions_per_week), 2) AS avg_sessions,
       ROUND(AVG(engagement_score), 2) AS avg_engagement,
       COUNT(CASE WHEN days_since_last_login <= 7 THEN 1 END) AS active_last_week
FROM user_behavior
GROUP BY cluster_name
ORDER BY avg_engagement DESC;
