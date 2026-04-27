# ============================================
# Insurance Customer Persona Analysis
# Technique: K-Means Clustering
# Dataset: Medical Insurance Charges (Kaggle)
# Author: Keerthi-ChandraV
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ── 1. Load Data ─────────────────────────────
df = pd.read_csv("insurance.csv")
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ── 2. Prepare Features ───────────────────────
# Select numerical columns only
# Text columns (sex, smoker, region) excluded —
# K-Means requires numerical input

features = ['age', 'bmi', 'children', 'charges']
X = df[features]

# Scale so all features contribute equally
# Without scaling, charges ($) would dominate over age and BMI
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 3. Find Optimal K (Elbow Method) ──────────
# Run K-Means for K=2 to K=10
# Inertia measures how tightly packed clusters are
# Look for the elbow — where improvement flattens

inertia = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(k_range, inertia, marker='o', color='steelblue', linewidth=2)
plt.title('Elbow Method — Finding Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.xticks(k_range)
plt.tight_layout()
plt.savefig('elbow_curve.png', dpi=150, bbox_inches='tight')
plt.show()
print("Elbow curve saved — optimal K=4 identified")

# ── 4. Run K-Means with K=4 ───────────────────
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
kmeans.fit(X_scaled)
df['cluster'] = kmeans.labels_

# ── 5. Profile Each Cluster ───────────────────
print("\nCustomers per cluster:")
print(df['cluster'].value_counts().sort_index())

print("\nCluster profiles — numerical features:")
print(df.groupby('cluster')[features].mean().round(2))

print("\nSmoking rate per cluster:")
smoking_rate = df.groupby('cluster')['smoker'].apply(
    lambda x: (x == 'yes').sum() / len(x) * 100
).round(1)
print(smoking_rate)

# ── 6. Visualise Customer Personas ────────────
plt.figure(figsize=(10, 6))

colors = ['steelblue', 'tomato', 'mediumseagreen', 'mediumpurple']
cluster_names = ['Older Moderate', 'High Risk Smokers', 'Young Families', 'Young Healthy']

for i in range(4):
    cluster_data = df[df['cluster'] == i]
    plt.scatter(
        cluster_data['bmi'],
        cluster_data['charges'],
        c=colors[i],
        label=f'Cluster {i}: {cluster_names[i]}',
        alpha=0.5
    )

plt.title('Customer Personas — BMI vs Charges', fontsize=14, fontweight='bold')
plt.xlabel('BMI')
plt.ylabel('Charges ($)')
plt.legend()
plt.tight_layout()
plt.savefig('customer_personas.png', dpi=150, bbox_inches='tight')
plt.show()
print("Persona chart saved.")

# ── 7. Export Results ─────────────────────────
df.to_csv('insurance_with_personas.csv', index=False)
print("\nFull dataset with persona labels exported to insurance_with_personas.csv")
print("\nAnalysis complete.")