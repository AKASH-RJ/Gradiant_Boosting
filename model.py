import pandas as pd
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("gradient_boosting.csv")

# Columns
numeric_cols = ['age', 'tenure', 'monthly_charges', 'total_charges']
cat_cols = ['Contract', 'InternetService']

# Create simple mapping encoders for categorical cols
encoders = {}
for col in cat_cols:
    uniques = df[col].astype(str).unique().tolist()
    mapping = {v: i for i, v in enumerate(uniques)}
    encoders[col] = {
        'mapping': mapping,
        'classes': uniques,
        'default': 0  # default index if unseen
    }
    df[col + '_enc'] = df[col].map(mapping).fillna(0).astype(int)

# Prepare features and target
feature_cols = numeric_cols + [c + '_enc' for c in cat_cols]
X = df[feature_cols].astype(float)
y = df['Churn'].map({'No': 0, 'Yes': 1}).astype(int)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Gradient Boosting classifier
model = GradientBoostingClassifier(random_state=42, n_estimators=100)
model.fit(X_scaled, y)

# Save model, scaler, and encoders
joblib.dump(model, "gb_churn_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(encoders, "encoders.pkl")

print("Model, scaler, and encoders saved as gb_churn_model.pkl, scaler.pkl, encoders.pkl")
