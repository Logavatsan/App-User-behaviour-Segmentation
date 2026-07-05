# App User Behavior Segmentation - MySQL Integration and Streamlit Dashboard
# Run project.py first, then: python project1.py (for MySQL)
# Launch dashboard with: streamlit run project1.py

import pandas as pd
import mysql.connector
from mysql.connector import Error
import os
import streamlit as st
import matplotlib.pyplot as plt


def setup_mysql():
    """Load cleaned data into MySQL and create SQL query file."""
    print("=" * 60)
    print("MYSQL INTEGRATION SETUP")
    print("=" * 60)

    db_host = "localhost"
    db_user = "root"
    db_password = ""
    db_name = "app_user_segmentation"

    if not os.path.exists('mysql_ready_data.csv'):
        print("ERROR: mysql_ready_data.csv not found!")
        print("Please run project.py first.")
        return

    mysql_df = pd.read_csv('mysql_ready_data.csv')
    print("Loaded mysql_ready_data.csv with", len(mysql_df), "rows")

    try:
        connection = mysql.connector.connect(
            host=db_host,
            user=db_user,
            password=db_password
        )

        if connection.is_connected():
            print("Connected to MySQL server")
            cursor = connection.cursor()

            cursor.execute("CREATE DATABASE IF NOT EXISTS " + db_name)
            print("Database ready:", db_name)

            cursor.execute("USE " + db_name)
            cursor.execute("DROP TABLE IF EXISTS user_behavior")

            create_table_query = """
            CREATE TABLE user_behavior (
                user_id INT PRIMARY KEY,
                age INT,
                gender VARCHAR(20),
                country VARCHAR(50),
                device_type VARCHAR(20),
                app_version VARCHAR(10),
                sessions_per_week INT,
                avg_session_duration_min FLOAT,
                daily_active_minutes FLOAT,
                engagement_score FLOAT,
                churn_risk_score FLOAT,
                subscription_type VARCHAR(20),
                marketing_source VARCHAR(50),
                days_since_last_login INT,
                cluster INT,
                cluster_name VARCHAR(50)
            )
            """
            cursor.execute(create_table_query)
            print("Table user_behavior created")

            insert_query = """
            INSERT INTO user_behavior (
                user_id, age, gender, country, device_type, app_version,
                sessions_per_week, avg_session_duration_min, daily_active_minutes,
                engagement_score, churn_risk_score, subscription_type,
                marketing_source, days_since_last_login, cluster, cluster_name
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                engagement_score = VALUES(engagement_score),
                churn_risk_score = VALUES(churn_risk_score),
                cluster = VALUES(cluster),
                cluster_name = VALUES(cluster_name)
            """

            inserted = 0
            for index, row in mysql_df.iterrows():
                values = (
                    int(row['user_id']),
                    int(row['age']),
                    str(row['gender']),
                    str(row['country']),
                    str(row['device_type']),
                    str(row['app_version']),
                    int(row['sessions_per_week']),
                    float(row['avg_session_duration_min']),
                    float(row['daily_active_minutes']),
                    float(row['engagement_score']),
                    float(row['churn_risk_score']),
                    str(row['subscription_type']),
                    str(row['marketing_source']),
                    int(row['days_since_last_login']),
                    int(row['cluster']),
                    str(row['cluster_name'])
                )
                cursor.execute(insert_query, values)
                inserted += 1

                if inserted % 10000 == 0:
                    print("Inserted", inserted, "rows...")

            connection.commit()
            print("Total rows inserted:", inserted)

            cursor.execute("""
                DELETE t1 FROM user_behavior t1
                INNER JOIN user_behavior t2
                WHERE t1.user_id = t2.user_id AND t1.user_id > t2.user_id
            """)
            connection.commit()
            print("Duplicate check completed")

            cursor.execute("SELECT COUNT(*) FROM user_behavior")
            count = cursor.fetchone()[0]
            print("Total records in database:", count)

            cursor.close()
            connection.close()
            print("MySQL connection closed")

    except Error as e:
        print("MySQL Error:", e)
        print("Note: Make sure MySQL server is running on localhost")
        print("You can still use the Streamlit dashboard without MySQL")

    print("\nCreating app_user_queries.sql...")

    sql_queries = """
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
"""

    with open('app_user_queries.sql', 'w') as f:
        f.write(sql_queries)

    print("Saved: app_user_queries.sql")
    print("\nTo launch dashboard, run: streamlit run project1.py")


def run_dashboard():
    """Streamlit dashboard for user segmentation results."""
    st.set_page_config(page_title="App User Segmentation Dashboard", layout="wide")

    st.title("App User Behavior Segmentation Dashboard")
    st.write("Unsupervised ML clustering results for app user behavior analysis")

    if not os.path.exists('streamlit_ready_data.csv'):
        st.error("streamlit_ready_data.csv not found. Please run project.py first.")
        st.stop()

    data = pd.read_csv('streamlit_ready_data.csv')

    st.sidebar.header("Filters")

    country_list = ['All'] + sorted(data['country'].unique().tolist())
    gender_list = ['All'] + sorted(data['gender'].unique().tolist())
    device_list = ['All'] + sorted(data['device_type'].unique().tolist())
    subscription_list = ['All'] + sorted(data['subscription_type'].unique().tolist())
    cluster_list = ['All'] + sorted(data['cluster_name'].unique().tolist())

    selected_country = st.sidebar.selectbox("Country", country_list)
    selected_gender = st.sidebar.selectbox("Gender", gender_list)
    selected_device = st.sidebar.selectbox("Device Type", device_list)
    selected_subscription = st.sidebar.selectbox("Subscription Type", subscription_list)
    selected_cluster = st.sidebar.selectbox("Cluster", cluster_list)

    filtered = data.copy()

    if selected_country != 'All':
        filtered = filtered[filtered['country'] == selected_country]
    if selected_gender != 'All':
        filtered = filtered[filtered['gender'] == selected_gender]
    if selected_device != 'All':
        filtered = filtered[filtered['device_type'] == selected_device]
    if selected_subscription != 'All':
        filtered = filtered[filtered['subscription_type'] == selected_subscription]
    if selected_cluster != 'All':
        filtered = filtered[filtered['cluster_name'] == selected_cluster]

    st.subheader("Key Performance Indicators")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Users", len(filtered))

    with col2:
        high_eng_count = len(filtered[filtered['cluster_name'] == 'High Engagement Users'])
        st.metric("High Engagement Users", high_eng_count)

    with col3:
        at_risk_count = len(filtered[filtered['cluster_name'] == 'Low Engagement / At-Risk Users'])
        st.metric("At-Risk Users", at_risk_count)

    with col4:
        avg_eng = round(filtered['engagement_score'].mean(), 2)
        st.metric("Average Engagement Score", avg_eng)

    col5, col6, col7 = st.columns(3)

    with col5:
        avg_session = round(filtered['avg_session_duration_min'].mean(), 2)
        st.metric("Average Session Duration (min)", avg_session)

    with col6:
        avg_churn = round(filtered['churn_risk_score'].mean(), 2)
        st.metric("Average Churn Risk", avg_churn)

    with col7:
        active_users = len(filtered[filtered['days_since_last_login'] <= 7])
        active_pct = round(active_users / len(filtered) * 100, 1) if len(filtered) > 0 else 0
        st.metric("Active User %", str(active_pct) + "%")

    st.divider()
    st.subheader("Analytics Charts")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.write("**Cluster Distribution**")
        st.bar_chart(filtered['cluster_name'].value_counts())

    with chart_col2:
        st.write("**Engagement Score Distribution**")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(filtered['engagement_score'], bins=25, color='steelblue', edgecolor='black')
        ax.set_xlabel('Engagement Score')
        ax.set_ylabel('Users')
        st.pyplot(fig)
        plt.close()

    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        st.write("**Churn Risk Distribution**")
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.hist(filtered['churn_risk_score'], bins=25, color='coral', edgecolor='black')
        ax2.set_xlabel('Churn Risk Score')
        ax2.set_ylabel('Users')
        st.pyplot(fig2)
        plt.close()

    with chart_col4:
        st.write("**PCA Cluster Visualization**")
        if 'pca1' in filtered.columns and 'pca2' in filtered.columns:
            fig3, ax3 = plt.subplots(figsize=(8, 4))
            sample = filtered.sample(min(5000, len(filtered)), random_state=42)
            ax3.scatter(sample['pca1'], sample['pca2'], c=sample['cluster'], cmap='viridis', alpha=0.5, s=8)
            ax3.set_xlabel('PCA 1')
            ax3.set_ylabel('PCA 2')
            st.pyplot(fig3)
            plt.close()

    chart_col5, chart_col6 = st.columns(2)

    with chart_col5:
        st.write("**Country Engagement**")
        country_eng = filtered.groupby('country')['engagement_score'].mean().sort_values(ascending=False)
        st.bar_chart(country_eng)

    with chart_col6:
        st.write("**Subscription Behavior**")
        sub_eng = filtered.groupby('subscription_type')['engagement_score'].mean()
        st.bar_chart(sub_eng)

    st.write("**Marketing Source Performance**")
    mkt_eng = filtered.groupby('marketing_source')['engagement_score'].mean().sort_values(ascending=False)
    st.bar_chart(mkt_eng)

    st.subheader("Filtered Data Preview")
    st.dataframe(filtered.head(100))

    st.divider()
    st.write("Project: App User Behavior Segmentation Using Unsupervised Machine Learning")


if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is not None:
            run_dashboard()
        else:
            setup_mysql()
    except Exception:
        setup_mysql()
else:
    run_dashboard()
