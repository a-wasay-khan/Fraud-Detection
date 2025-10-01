"""
Internship Applications Anomaly Detection with Alerts (Email/Slack Ready)
------------------------------------------------------------------------
Objective: Identify anomalies in internship applications to prevent fake entries.

Features:
- Duplicate / Rapid Submission / Inconsistent Data Checks
- Machine Learning (Isolation Forest & K-Means Clustering)
- Alerts via Console + Email + Slack (optional)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import smtplib
from email.mime.text import MIMEText
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import requests

# ==============================
# CONFIG (Update these values)
# ==============================
SEND_EMAIL = False   # Set True to enable email alerts
SEND_SLACK = False   # Set True to enable Slack alerts

EMAIL_FROM = "your_email@gmail.com"
EMAIL_TO = "recipient_email@gmail.com"
EMAIL_PASS = "your_app_password"   # Use app password if Gmail

SLACK_WEBHOOK_URL = "https://hooks.slack.com/services/XXXX/XXXX/XXXX"

# ==============================
# Helper Functions
# ==============================
def send_email_alert(subject, body):
    if not SEND_EMAIL:
        return
    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = EMAIL_FROM
    msg["To"] = EMAIL_TO

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(EMAIL_FROM, EMAIL_PASS)
            server.sendmail(EMAIL_FROM, EMAIL_TO, msg.as_string())
        print("📧 Email alert sent!")
    except Exception as e:
        print("❌ Failed to send email:", e)


def send_slack_alert(message):
    if not SEND_SLACK:
        return
    try:
        response = requests.post(SLACK_WEBHOOK_URL, json={"text": message})
        if response.status_code == 200:
            print("💬 Slack alert sent!")
        else:
            print("❌ Slack alert failed:", response.text)
    except Exception as e:
        print("❌ Failed to send Slack alert:", e)


def alert(message):
    print(message)
    send_email_alert("🚨 Internship App Anomaly Alert", message)
    send_slack_alert(message)

# ==============================
# Load dataset
# ==============================
df = pd.read_csv(r"D:\awk\data\creditcard.csv")
print("✅ Dataset loaded:", df.shape)

# Duplicate check
duplicates = df.duplicated().sum()
if duplicates > 0:
    alert(f"⚠️ ALERT: {duplicates} duplicate entries detected!")

# Rapid submission check (if Time column exists)
if 'Time' in df.columns:
    df['submission_gap'] = df['Time'].diff().fillna(0)
    rapid_submissions = (df['submission_gap'] < 2).sum()
    if rapid_submissions > 0:
        alert(f"⚠️ ALERT: {rapid_submissions} rapid submissions detected (gap < 2s)!")

# Missing values
missing = df.isnull().sum().sum()
if missing > 0:
    alert(f"⚠️ ALERT: {missing} missing values detected in dataset!")

# Standardize features
X_scaled = StandardScaler().fit_transform(df.drop(columns=['Class']) if 'Class' in df.columns else df)

# Isolation Forest
iso = IsolationForest(contamination=0.02, random_state=42)
df['anomaly_iso'] = iso.fit_predict(X_scaled)
df['anomaly_iso'] = df['anomaly_iso'].map({1: 0, -1: 1})
if df['anomaly_iso'].sum() > 0:
    alert(f"⚠️ ALERT: Isolation Forest detected {df['anomaly_iso'].sum()} anomalies!")

# KMeans clustering
kmeans = KMeans(n_clusters=2, random_state=42)
df['cluster'] = kmeans.fit_predict(X_scaled)
min_cluster = df['cluster'].value_counts().idxmin()
df['anomaly_kmeans'] = (df['cluster'] == min_cluster).astype(int)
if df['anomaly_kmeans'].sum() > 0:
    alert(f"⚠️ ALERT: KMeans detected {df['anomaly_kmeans'].sum()} anomalies!")

# Visualization
plt.figure(figsize=(8,6))
sns.scatterplot(x=X_scaled[:,0], y=X_scaled[:,1], hue=df['anomaly_iso'], palette='coolwarm', alpha=0.5)
plt.title("Isolation Forest Anomalies")
plt.show()

# Save results
df.to_csv("internship_applications_flagged.csv", index=False)
print("\n💾 Results saved to internship_applications_flagged.csv")
