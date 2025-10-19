# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import pickle

# Step 1: Load CSV
df = pd.read_csv("loan_data.csv")

# Step 2: Split into X and y
X = df[["income", "credit_score"]]
y = df["loan_approved"]

# Step 3: Scale Features
scaler = StandardScaler()          # ✅ create instance
X_scaled = scaler.fit_transform(X) # ✅ fit and transform

# Step 4: Train Model
model = LogisticRegression()
model.fit(X_scaled, y)

# Step 5: Save model and scaler
with open("model.pkl", "wb") as f:
    pickle.dump({"model": model, "scaler": scaler}, f)

print("✅ Model trained and saved as model.pkl")
