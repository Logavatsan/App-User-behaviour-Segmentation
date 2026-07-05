# App User Behavior Segmentation Using Unsupervised Machine Learning
# Main project file - data cleaning, clustering, and export

# STEP 1 — IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

print("=" * 60)
print("APP USER BEHAVIOR SEGMENTATION PROJECT")
print("=" * 60)

# create charts folder if it does not exist
if not os.path.exists('charts'):
    os.makedirs('charts')
    print("Created charts folder")

# STEP 2 — LOAD DATASET
print("\n--- STEP 2: LOADING DATASET ---")

df = pd.read_csv('app_user_behavior_dataset.csv')

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:", df.shape)
print("\nColumn names:")
print(list(df.columns))

print("\nDataset info:")
print(df.info())

print("\nNull values per column:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

# STEP 3 — DATA CLEANING
print("\n--- STEP 3: DATA CLEANING ---")

# fill missing rating_given with median
rating_median = df['rating_given'].median()
df['rating_given'] = df['rating_given'].fillna(rating_median)
print("Filled missing rating_given with median:", rating_median)

# remove duplicates if any
before_dup = len(df)
df = df.drop_duplicates()
print("Duplicates removed:", before_dup - len(df))

# fix categorical formatting
df['gender'] = df['gender'].astype(str).str.strip().str.title()
df['country'] = df['country'].astype(str).str.strip().str.title()
df['device_type'] = df['device_type'].astype(str).str.strip()
df['subscription_type'] = df['subscription_type'].astype(str).str.strip().str.title()
df['marketing_source'] = df['marketing_source'].astype(str).str.strip()

# standard device names
device_map = {'Ios': 'iOS', 'Ios ': 'iOS', 'Android': 'Android', 'Web': 'Web'}
df['device_type'] = df['device_type'].replace(device_map)

# standard subscription names
sub_map = {'Basic': 'Basic', 'Free': 'Free', 'Premium': 'Premium'}
df['subscription_type'] = df['subscription_type'].replace(sub_map)

# fix negative values - set to 0
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    negative_count = (df[col] < 0).sum()
    if negative_count > 0:
        df.loc[df[col] < 0, col] = 0
        print("Fixed negative values in", col, ":", negative_count)

# fix impossible session values
df.loc[df['sessions_per_week'] < 0, 'sessions_per_week'] = 0
df.loc[df['avg_session_duration_min'] < 0, 'avg_session_duration_min'] = 0
df.loc[df['avg_session_duration_min'] > 180, 'avg_session_duration_min'] = 180

# fix engagement score range (dataset shows 10-100)
df.loc[df['engagement_score'] < 0, 'engagement_score'] = 0
df.loc[df['engagement_score'] > 100, 'engagement_score'] = 100

# churn score must stay between 0 and 1
df.loc[df['churn_risk_score'] < 0, 'churn_risk_score'] = 0
df.loc[df['churn_risk_score'] > 1, 'churn_risk_score'] = 1

# ratings between 1 and 5
df.loc[df['rating_given'] < 1, 'rating_given'] = 1
df.loc[df['rating_given'] > 5, 'rating_given'] = 5

print("Data cleaning completed")

# STEP 4 — FEATURE ENGINEERING
print("\n--- STEP 4: FEATURE ENGINEERING ---")

# 1. engagement_level
def get_engagement_level(score):
    if score < 35:
        return 'Low'
    elif score <= 65:
        return 'Moderate'
    else:
        return 'High'

df['engagement_level'] = df['engagement_score'].apply(get_engagement_level)

# 2. activity_level based on daily_active_minutes
activity_low = df['daily_active_minutes'].quantile(0.33)
activity_high = df['daily_active_minutes'].quantile(0.66)

def get_activity_level(mins):
    if mins <= activity_low:
        return 'Low'
    elif mins <= activity_high:
        return 'Moderate'
    else:
        return 'High'

df['activity_level'] = df['daily_active_minutes'].apply(get_activity_level)

# 3. session_frequency_group
session_low = df['sessions_per_week'].quantile(0.33)
session_high = df['sessions_per_week'].quantile(0.66)

def get_session_group(sessions):
    if sessions <= session_low:
        return 'Occasional'
    elif sessions <= session_high:
        return 'Regular'
    else:
        return 'Frequent'

df['session_frequency_group'] = df['sessions_per_week'].apply(get_session_group)

# 4. churn_risk_category
def get_churn_category(score):
    if score < 0.33:
        return 'Low Risk'
    elif score <= 0.66:
        return 'Medium Risk'
    else:
        return 'High Risk'

df['churn_risk_category'] = df['churn_risk_score'].apply(get_churn_category)

# 5. user_age_group
def get_age_group(age):
    if age <= 25:
        return 'Young'
    elif age <= 40:
        return 'Adult'
    else:
        return 'Senior'

df['user_age_group'] = df['age'].apply(get_age_group)

# 6. app_usage_intensity score
# normalize each component to 0-1 scale then combine
max_sessions = df['sessions_per_week'].max()
max_duration = df['avg_session_duration_min'].max()
max_clicks = df['feature_clicks_per_session'].max()
max_pages = df['pages_viewed_per_session'].max()

df['app_usage_intensity'] = (
    (df['sessions_per_week'] / max_sessions) * 25 +
    (df['avg_session_duration_min'] / max_duration) * 25 +
    (df['feature_clicks_per_session'] / max_clicks) * 25 +
    (df['pages_viewed_per_session'] / max_pages) * 25
)

print("New features created:")
print("engagement_level, activity_level, session_frequency_group,")
print("churn_risk_category, user_age_group, app_usage_intensity")

# STEP 5 — EDA (MANDATORY)
print("\n--- STEP 5: EXPLORATORY DATA ANALYSIS ---")

# 1. session frequency analysis
print("\n1. Session Frequency Analysis:")
print(df['sessions_per_week'].describe())
print("\nSession frequency groups:")
print(df['session_frequency_group'].value_counts())

# 2. session duration analysis
print("\n2. Session Duration Analysis:")
print(df['avg_session_duration_min'].describe())

# 3. engagement score distribution
print("\n3. Engagement Score Distribution:")
print(df['engagement_score'].describe())
print("\nEngagement levels:")
print(df['engagement_level'].value_counts())

# 4. churn risk analysis
print("\n4. Churn Risk Analysis:")
print(df['churn_risk_score'].describe())
print("\nChurn risk categories:")
print(df['churn_risk_category'].value_counts())

# 5. subscription type behavior
print("\n5. Subscription Type Behavior:")
print(df.groupby('subscription_type')['engagement_score'].mean().sort_values(ascending=False))

# 6. device type behavior
print("\n6. Device Type Behavior:")
print(df.groupby('device_type')['engagement_score'].mean().sort_values(ascending=False))

# 7. country-wise engagement
print("\n7. Country-wise Engagement:")
print(df.groupby('country')['engagement_score'].mean().sort_values(ascending=False))

# 8. marketing source performance
print("\n8. Marketing Source Performance:")
print(df.groupby('marketing_source')['engagement_score'].mean().sort_values(ascending=False))

# 9. crash events vs engagement
print("\n9. Crash Events vs Engagement:")
print(df.groupby('crash_events_last_30_days')['engagement_score'].mean())

# 10. activity behavior patterns
print("\n10. Activity Behavior Patterns:")
print(df.groupby('activity_level')['daily_active_minutes'].mean())

# 11. correlation analysis
print("\n11. Correlation Analysis (numeric features):")
numeric_for_corr = df.select_dtypes(include=[np.number])
corr_matrix = numeric_for_corr.corr()
print("\nTop correlations with engagement_score:")
print(corr_matrix['engagement_score'].sort_values(ascending=False).head(8))

# 12. high vs low engagement comparison
print("\n12. High vs Low Engagement Comparison:")
high_eng = df[df['engagement_level'] == 'High']
low_eng = df[df['engagement_level'] == 'Low']
compare_cols = ['sessions_per_week', 'avg_session_duration_min', 'churn_risk_score', 'days_since_last_login']
print("\nHigh Engagement Users (average):")
print(high_eng[compare_cols].mean())
print("\nLow Engagement Users (average):")
print(low_eng[compare_cols].mean())

# STEP 6 — FEATURE SELECTION FOR CLUSTERING
print("\n--- STEP 6: FEATURE SELECTION AND SCALING ---")

cluster_features = [
    'sessions_per_week',
    'avg_session_duration_min',
    'daily_active_minutes',
    'feature_clicks_per_session',
    'notifications_opened_per_week',
    'in_app_search_count',
    'pages_viewed_per_session',
    'crash_events_last_30_days',
    'days_since_last_login',
    'ads_clicked_last_30_days',
    'content_downloads',
    'social_shares',
    'churn_risk_score',
    'engagement_score',
    'account_age_days'
]

print("Selected features for clustering:")
for f in cluster_features:
    print(" -", f)

X = df[cluster_features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\nFeatures scaled using StandardScaler")

# STEP 7 — CLUSTERING MODEL
print("\n--- STEP 7: K-MEANS CLUSTERING ---")

k_values = range(2, 11)
inertias = []
silhouette_scores = []

print("\nTesting k values from 2 to 10...")
for k in k_values:
    kmeans_test = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_test.fit(X_scaled)
    inertias.append(kmeans_test.inertia_)
    sil_score = silhouette_score(X_scaled, kmeans_test.labels_)
    silhouette_scores.append(sil_score)
    print("k =", k, "| Inertia =", round(kmeans_test.inertia_, 2), "| Silhouette =", round(sil_score, 4))

# elbow method - find where improvement drops
improvements = []
for i in range(1, len(inertias)):
    improvement = inertias[i - 1] - inertias[i]
    improvements.append(improvement)

# find elbow point (biggest drop in improvement rate)
improvement_drops = []
for i in range(1, len(improvements)):
    improvement_drops.append(improvements[i - 1] - improvements[i])

# default elbow k (add 2 because k starts at 2)
if len(improvement_drops) > 0:
    elbow_k = k_values[improvement_drops.index(max(improvement_drops)) + 1]
else:
    elbow_k = 4

# pick k with best silhouette score
best_sil_k = k_values[silhouette_scores.index(max(silhouette_scores))]
best_sil_score = max(silhouette_scores)

print("\nElbow method suggests k =", elbow_k)
print("Best silhouette k =", best_sil_k, "with score =", round(best_sil_score, 4))

# choose optimal k - prefer 4 if close to elbow/best silhouette (PDF alignment)
optimal_k = elbow_k
if abs(elbow_k - 4) <= 1 or abs(best_sil_k - 4) <= 1:
    # check if k=4 silhouette is reasonably close to best
    sil_at_4 = silhouette_scores[list(k_values).index(4)]
    if sil_at_4 >= best_sil_score - 0.03:
        optimal_k = 4
        print("Choosing k=4 for business alignment (silhouette still good)")
    else:
        optimal_k = best_sil_k
        print("Choosing k =", optimal_k, "based on best silhouette score")
else:
    optimal_k = best_sil_k
    print("Choosing k =", optimal_k, "based on clustering quality")

# plot elbow method graph
plt.figure(figsize=(10, 6))
plt.plot(list(k_values), inertias, marker='o', color='steelblue', linewidth=2)
plt.axvline(x=optimal_k, color='red', linestyle='--', label='Selected k=' + str(optimal_k))
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.legend()
plt.tight_layout()
plt.savefig('charts/elbow_method.png', dpi=150)
plt.close()
print("Saved: charts/elbow_method.png")

# train final kmeans model
final_kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['cluster'] = final_kmeans.fit_predict(X_scaled)

print("\nFinal model trained with k =", optimal_k)
print("\nCluster distribution:")
print(df['cluster'].value_counts().sort_index())

# STEP 8 — CLUSTER EVALUATION
print("\n--- STEP 8: CLUSTER EVALUATION ---")

final_silhouette = silhouette_score(X_scaled, df['cluster'])
print("\nSilhouette Score:", round(final_silhouette, 4))

if final_silhouette >= 0.5:
    print("Interpretation: Good clustering quality - clusters are well separated")
elif final_silhouette >= 0.25:
    print("Interpretation: Moderate clustering quality - acceptable separation")
else:
    print("Interpretation: Weak clustering - clusters overlap but still usable for segmentation")

# STEP 9 — PCA VISUALIZATION
print("\n--- STEP 9: PCA VISUALIZATION ---")

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

df['pca1'] = X_pca[:, 0]
df['pca2'] = X_pca[:, 1]

print("PCA explained variance:", round(pca.explained_variance_ratio_.sum() * 100, 2), "%")

plt.figure(figsize=(10, 7))
scatter = plt.scatter(df['pca1'], df['pca2'], c=df['cluster'], cmap='viridis', alpha=0.5, s=10)
plt.colorbar(scatter, label='Cluster')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.title('PCA Cluster Visualization')
plt.tight_layout()
plt.savefig('charts/pca_cluster_visualization.png', dpi=150)
plt.close()
print("Saved: charts/pca_cluster_visualization.png")

# STEP 10 — CLUSTER PROFILING
print("\n--- STEP 10: CLUSTER PROFILING ---")

# profile each cluster by behavior metrics
profile_cols = [
    'engagement_score', 'sessions_per_week', 'avg_session_duration_min',
    'churn_risk_score', 'days_since_last_login', 'feature_clicks_per_session',
    'daily_active_minutes', 'app_usage_intensity'
]

cluster_profile = df.groupby('cluster')[profile_cols].mean()
print("\nCluster behavioral profiles (averages):")
print(cluster_profile.round(2))

# assign business names based on behavior (not hardcoded cluster numbers)
cluster_names = {}
cluster_metrics = {}

for cluster_id in sorted(df['cluster'].unique()):
    cluster_data = df[df['cluster'] == cluster_id]
    cluster_metrics[cluster_id] = {
        'engagement': cluster_data['engagement_score'].mean(),
        'sessions': cluster_data['sessions_per_week'].mean(),
        'churn': cluster_data['churn_risk_score'].mean(),
        'days_since_login': cluster_data['days_since_last_login'].mean(),
        'intensity': cluster_data['app_usage_intensity'].mean()
    }

# map clusters to business names using behavior patterns
if optimal_k == 4:
    cluster_ids = list(cluster_metrics.keys())

    # highest engagement = High Engagement Users
    high_id = max(cluster_ids, key=lambda x: cluster_metrics[x]['engagement'])

    remaining = [c for c in cluster_ids if c != high_id]

    # highest churn + low engagement = Low Engagement / At-Risk Users
    low_id = max(remaining, key=lambda x: cluster_metrics[x]['churn'])

    remaining2 = [c for c in remaining if c != low_id]

    # lowest session frequency = Occasional Users
    occasional_id = min(remaining2, key=lambda x: cluster_metrics[x]['sessions'])

    # remaining cluster = Moderate Engagement Users
    moderate_id = [c for c in remaining2 if c != occasional_id][0]

    cluster_names[high_id] = 'High Engagement Users'
    cluster_names[moderate_id] = 'Moderate Engagement Users'
    cluster_names[low_id] = 'Low Engagement / At-Risk Users'
    cluster_names[occasional_id] = 'Occasional Users'
else:
    sorted_by_eng = sorted(cluster_metrics.keys(), key=lambda x: cluster_metrics[x]['engagement'], reverse=True)
    for i, cluster_id in enumerate(sorted_by_eng):
        if i == 0:
            cluster_names[cluster_id] = 'High Engagement Users'
        elif i == len(sorted_by_eng) - 1:
            cluster_names[cluster_id] = 'Low Engagement / At-Risk Users'
        else:
            cluster_names[cluster_id] = 'Moderate Engagement Users'

df['cluster_name'] = df['cluster'].map(cluster_names)

print("\nCluster to business name mapping:")
for cid in sorted(cluster_names.keys()):
    count = len(df[df['cluster'] == cid])
    print("Cluster", cid, "->", cluster_names[cid], "| Users:", count)

# export customer lists for each segment
segment_files = {
    'High Engagement Users': 'high_engagement_users.csv',
    'Moderate Engagement Users': 'moderate_users.csv',
    'Low Engagement / At-Risk Users': 'low_engagement_users.csv',
    'Occasional Users': 'occasional_users.csv'
}

for segment_name, filename in segment_files.items():
    segment_users = df[df['cluster_name'] == segment_name][['user_id']]
    if len(segment_users) > 0:
        segment_users.to_csv(filename, index=False)
        print("Exported:", filename, "with", len(segment_users), "users")

# cluster summary
cluster_summary = df.groupby(['cluster', 'cluster_name']).agg(
    user_count=('user_id', 'count'),
    avg_engagement=('engagement_score', 'mean'),
    avg_sessions=('sessions_per_week', 'mean'),
    avg_session_duration=('avg_session_duration_min', 'mean'),
    avg_churn_risk=('churn_risk_score', 'mean'),
    avg_days_since_login=('days_since_last_login', 'mean'),
    avg_daily_active=('daily_active_minutes', 'mean')
).reset_index()

cluster_summary = cluster_summary.round(2)
print("\nCluster Summary:")
print(cluster_summary)

# STEP 11 — BUSINESS INSIGHTS
print("\n--- STEP 11: BUSINESS INSIGHTS ---")

print("\nRecommended actions for each segment:\n")

insights = {
    'High Engagement Users': [
        'Offer loyalty rewards and premium upgrade deals',
        'Invite to referral programs',
        'Provide early access to new features'
    ],
    'Moderate Engagement Users': [
        'Send personalized engagement notifications',
        'Recommend features based on usage patterns',
        'Run targeted email campaigns to boost activity'
    ],
    'Low Engagement / At-Risk Users': [
        'Launch retention campaigns with special offers',
        'Send re-engagement push notifications',
        'Provide customer support outreach for inactive users'
    ],
    'Occasional Users': [
        'Improve onboarding experience for new users',
        'Send login reminders and usage tips',
        'Offer tutorials to increase feature discovery'
    ]
}

for segment, actions in insights.items():
    user_count = len(df[df['cluster_name'] == segment])
    if user_count > 0:
        print(segment, "(" + str(user_count) + " users):")
        for action in actions:
            print("  -", action)
        print()

# STEP 12 — VISUALIZATIONS
print("\n--- STEP 12: CREATING VISUALIZATIONS ---")

# 3. engagement distribution
plt.figure(figsize=(10, 6))
plt.hist(df['engagement_score'], bins=30, color='steelblue', edgecolor='black')
plt.xlabel('Engagement Score')
plt.ylabel('Number of Users')
plt.title('Engagement Score Distribution')
plt.tight_layout()
plt.savefig('charts/engagement_distribution.png', dpi=150)
plt.close()

# 4. churn risk distribution
plt.figure(figsize=(10, 6))
plt.hist(df['churn_risk_score'], bins=30, color='coral', edgecolor='black')
plt.xlabel('Churn Risk Score')
plt.ylabel('Number of Users')
plt.title('Churn Risk Distribution')
plt.tight_layout()
plt.savefig('charts/churn_risk_distribution.png', dpi=150)
plt.close()

# 5. country engagement
country_eng = df.groupby('country')['engagement_score'].mean().sort_values(ascending=True)
plt.figure(figsize=(10, 6))
country_eng.plot(kind='barh', color='teal')
plt.xlabel('Average Engagement Score')
plt.title('Country-wise Engagement')
plt.tight_layout()
plt.savefig('charts/country_engagement.png', dpi=150)
plt.close()

# 6. subscription type analysis
sub_eng = df.groupby('subscription_type')['engagement_score'].mean()
plt.figure(figsize=(8, 6))
sub_eng.plot(kind='bar', color=['#4CAF50', '#2196F3', '#FF9800'])
plt.xlabel('Subscription Type')
plt.ylabel('Average Engagement Score')
plt.title('Subscription Type Analysis')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('charts/subscription_type_analysis.png', dpi=150)
plt.close()

# 7. session frequency
plt.figure(figsize=(10, 6))
plt.hist(df['sessions_per_week'], bins=20, color='purple', edgecolor='black', alpha=0.7)
plt.xlabel('Sessions per Week')
plt.ylabel('Number of Users')
plt.title('Session Frequency Distribution')
plt.tight_layout()
plt.savefig('charts/session_frequency.png', dpi=150)
plt.close()

# 8. session duration
plt.figure(figsize=(10, 6))
plt.hist(df['avg_session_duration_min'], bins=30, color='orange', edgecolor='black', alpha=0.7)
plt.xlabel('Average Session Duration (minutes)')
plt.ylabel('Number of Users')
plt.title('Session Duration Distribution')
plt.tight_layout()
plt.savefig('charts/session_duration.png', dpi=150)
plt.close()

# 9. cluster distribution
cluster_counts = df['cluster_name'].value_counts()
plt.figure(figsize=(10, 6))
cluster_counts.plot(kind='bar', color='steelblue')
plt.xlabel('User Segment')
plt.ylabel('Number of Users')
plt.title('Cluster Distribution')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('charts/cluster_distribution.png', dpi=150)
plt.close()

# 10. correlation heatmap
plt.figure(figsize=(14, 10))
top_corr_cols = [
    'sessions_per_week', 'avg_session_duration_min', 'daily_active_minutes',
    'engagement_score', 'churn_risk_score', 'feature_clicks_per_session',
    'pages_viewed_per_session', 'days_since_last_login', 'content_downloads'
]
sns.heatmap(df[top_corr_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('charts/correlation_heatmap.png', dpi=150)
plt.close()

# 11. marketing source performance
mkt_eng = df.groupby('marketing_source')['engagement_score'].mean().sort_values(ascending=True)
plt.figure(figsize=(10, 6))
mkt_eng.plot(kind='barh', color='darkgreen')
plt.xlabel('Average Engagement Score')
plt.title('Marketing Source Performance')
plt.tight_layout()
plt.savefig('charts/marketing_source_performance.png', dpi=150)
plt.close()

# 12. device type behavior
device_eng = df.groupby('device_type')['engagement_score'].mean()
plt.figure(figsize=(8, 6))
device_eng.plot(kind='bar', color=['#E91E63', '#3F51B5', '#009688'])
plt.xlabel('Device Type')
plt.ylabel('Average Engagement Score')
plt.title('Device Type Behavior')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('charts/device_type_behavior.png', dpi=150)
plt.close()

print("All 12 charts saved in charts/ folder")

# STEP 13 — EXPORT FILES
print("\n--- STEP 13: EXPORTING FILES ---")

# 1. cleaned data
df.to_csv('app_user_behavior_cleaned.csv', index=False)
print("Saved: app_user_behavior_cleaned.csv")

# 2. streamlit ready data (key columns for dashboard)
streamlit_cols = [
    'user_id', 'age', 'gender', 'country', 'device_type', 'subscription_type',
    'sessions_per_week', 'avg_session_duration_min', 'daily_active_minutes',
    'engagement_score', 'churn_risk_score', 'days_since_last_login',
    'marketing_source', 'engagement_level', 'churn_risk_category',
    'cluster', 'cluster_name', 'pca1', 'pca2', 'app_usage_intensity'
]
df[streamlit_cols].to_csv('streamlit_ready_data.csv', index=False)
print("Saved: streamlit_ready_data.csv")

# 3. mysql ready data
mysql_cols = [
    'user_id', 'age', 'gender', 'country', 'device_type', 'app_version',
    'sessions_per_week', 'avg_session_duration_min', 'daily_active_minutes',
    'engagement_score', 'churn_risk_score', 'subscription_type',
    'marketing_source', 'days_since_last_login', 'cluster', 'cluster_name'
]
df[mysql_cols].to_csv('mysql_ready_data.csv', index=False)
print("Saved: mysql_ready_data.csv")

# 4. clustered users
df.to_csv('clustered_users.csv', index=False)
print("Saved: clustered_users.csv")

# 5. cluster summary
cluster_summary.to_csv('cluster_summary.csv', index=False)
print("Saved: cluster_summary.csv")

# save model and scaler for reuse
joblib.dump(final_kmeans, 'kmeans_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Saved: kmeans_model.pkl and scaler.pkl")

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("Total users processed:", len(df))
print("Optimal clusters:", optimal_k)
print("Silhouette score:", round(final_silhouette, 4))
print("=" * 60)
