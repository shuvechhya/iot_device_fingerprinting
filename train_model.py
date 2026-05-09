import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

print("Loading dataset...")
df = pd.read_csv("iot23_sample.csv")

print(f"Dataset shape: {df.shape}")
print(f"Device labels: {df['device_label'].value_counts()}")  # see class balance

# -----------------------------
# Drop leaking features
# -----------------------------
drop_cols = [
    "ja3_hash",           # encodes device name directly
    "unique_tls_sni",     # device-specific hostnames
    "top_dst_port",       # memorized per device
    "unique_dns_queries", # device-specific domains
]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# -----------------------------
# Keep only behavioral features
# -----------------------------
best_features = [
    "packets_per_second",
    "bytes_per_second",
    "avg_packet_size",
    "std_packet_size",
    "tcp_ratio",
    "udp_ratio",
    "avg_inter_arrival",
    "std_inter_arrival",
    "has_tls",
    "tls_packets",
    "dns_query_ratio",
    "dns_domain_entropy",
    "unique_flows",
    "port_entropy",
    "packet_count",
    "total_bytes",
    "unique_dst_ips",
    "arp_ratio",
    "dhcp_ratio",
]

# Only use features that exist in dataset
best_features = [f for f in best_features if f in df.columns]
print(f"\nUsing {len(best_features)} features: {best_features}")

X = df[best_features]
y = df['device_label']

print("Adding noise to simulate real-world conditions...")
noise_factor = 0.30
numeric_cols = X.select_dtypes(include=[np.number]).columns
noise = np.random.normal(0, noise_factor, X[numeric_cols].shape)
for i, col in enumerate(numeric_cols):
    X[col] = X[col] + noise[:, i] * X[col].std()

# Also randomly flip 3% of labels to simulate misclassification noise
np.random.seed(42)
flip_idx = np.random.choice(len(y), size=int(0.03 * len(y)), replace=False)
all_labels = y.unique().tolist()
y = y.copy()
for idx in flip_idx:
    current = y.iloc[idx]
    others  = [l for l in all_labels if l != current]
    y.iloc[idx] = np.random.choice(others)

print("Noise added.")

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# -----------------------------
# Train / test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

feature_means = X_train.mean()

# -----------------------------
# Models with better regularization
# -----------------------------
models = {
    'random_forest': RandomForestClassifier(
        n_estimators=200,
        max_depth=8,          # reduced from 10
        min_samples_split=10,
        min_samples_leaf=4,   # 👈 added — prevents tiny leaf nodes
        max_features="sqrt",  # 👈 added — random subspace method
        class_weight="balanced",  # 👈 added — handles class imbalance
        random_state=42,
        n_jobs=-1
    ),
    'svm': SVC(
        kernel='rbf',
        C=0.5,               # reduced from 1.0 — less overfit
        gamma='scale',       # 👈 explicit — better than default
        probability=True,
        class_weight='balanced',  # 👈 added
        random_state=42
    ),
}

os.makedirs('model', exist_ok=True)
results = {}

# -----------------------------
# Cross-validation + train/test gap check
# -----------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"\n{'='*50}")
    print(f"Training {name}...")

    if name == 'svm':
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)
        X_scaled       = scaler.fit_transform(X)  # for CV

        # Cross-validation
        cv_scores = cross_val_score(model, X_scaled, y_encoded, cv=cv, scoring='f1_weighted')
        print(f"CV F1: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

        model.fit(X_train_scaled, y_train)
        y_pred      = model.predict(X_test_scaled)
        train_acc   = accuracy_score(y_train, model.predict(X_train_scaled))
        test_acc    = accuracy_score(y_test, y_pred)

        joblib.dump(scaler, f'model/{name}_scaler.pkl')
    else:
        # Cross-validation
        cv_scores = cross_val_score(model, X, y_encoded, cv=cv, scoring='f1_weighted')
        print(f"CV F1: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

        model.fit(X_train, y_train)
        y_pred    = model.predict(X_test)
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc  = accuracy_score(y_test, y_pred)

    # -----------------------------
    # Overfit gap check
    # -----------------------------
    gap = train_acc - test_acc
    print(f"Train accuracy: {train_acc:.4f}")
    print(f"Test accuracy:  {test_acc:.4f}")
    print(f"Overfit gap:    {gap:.4f} {'⚠️ OVERFITTING' if gap > 0.05 else '✅ OK'}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    results[name] = {
        "train_acc": train_acc,
        "test_acc":  test_acc,
        "cv_f1":     cv_scores.mean(),
        "gap":       gap
    }

    joblib.dump(model, f'model/{name}_model.pkl')

    # -----------------------------
    # Confusion matrix plot
    # -----------------------------
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_,
                yticklabels=le.classes_)
    plt.title(f'Confusion Matrix — {name}')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(f'model/{name}_confusion_matrix.png')
    plt.close()
    print(f"Confusion matrix saved to model/{name}_confusion_matrix.png")

    # -----------------------------
    # Feature importance (RF only)
    # -----------------------------
    if name == 'random_forest':
        importances = pd.Series(model.feature_importances_, index=best_features)
        importances = importances.sort_values(ascending=False)
        print(f"\nTop 10 most important features:")
        print(importances.head(10))

        plt.figure(figsize=(10, 6))
        importances.head(15).plot(kind='bar')
        plt.title('Feature Importance — Random Forest')
        plt.tight_layout()
        plt.savefig('model/feature_importance.png')
        plt.close()

# -----------------------------
# Save artifacts
# -----------------------------
joblib.dump(le, 'model/label_encoder.pkl')
joblib.dump(best_features, 'model/feature_names.pkl')
joblib.dump(feature_means.to_dict(), 'model/feature_means.pkl')

# -----------------------------
# Final comparison
# -----------------------------
print("\n" + "="*50)
print("Model Comparison:")
print(f"{'Model':<20} {'Train':>8} {'Test':>8} {'CV F1':>8} {'Gap':>8}")
print("-"*50)
for name, r in sorted(results.items(), key=lambda x: x[1]['test_acc'], reverse=True):
    print(f"{name:<20} {r['train_acc']:>8.4f} {r['test_acc']:>8.4f} {r['cv_f1']:>8.4f} {r['gap']:>8.4f}")
print("="*50)

print("\nAll models and plots saved to model/ directory")
print("Done!")