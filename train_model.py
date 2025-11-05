# train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# ----------------------------
# 1. Load the dataset
# ----------------------------
data_path = r"C:\Users\JAYA KRISHNA\Downloads\Employee_Salary_Prediction-main\adult_3_cleaned.csv"

if not os.path.exists(data_path):
    raise FileNotFoundError(f"❌ Dataset not found at: {data_path}")

data = pd.read_csv(data_path)

# ----------------------------
# 2. Clean and preprocess
# ----------------------------
data.columns = data.columns.str.strip()  # remove spaces from column names
data.dropna(inplace=True)  # drop missing rows

# Categorical columns to encode
categorical_cols = [
    'workclass', 'education', 'marital-status', 'occupation',
    'relationship', 'race', 'gender', 'native-country'
]

# Initialize encoders
label_encoders = {}

# Encode all categorical columns
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le  # store encoders if you want to reuse them later

# Encode the target column
target_encoder = LabelEncoder()
data['income'] = target_encoder.fit_transform(data['income'])

# ----------------------------
# 3. Split into features and target
# ----------------------------
X = data.drop('income', axis=1)
y = data['income']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 4. Train the model
# ----------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ----------------------------
# 5. Evaluate
# ----------------------------
accuracy = model.score(X_test, y_test)
print("✅ Model trained successfully!")
print(f"📊 Test Accuracy: {accuracy * 100:.2f}%")

# ----------------------------
# 6. Save model and encoders
# ----------------------------
model_path = os.path.join(os.path.dirname(data_path), "model.pkl")

with open(model_path, 'wb') as f:
    pickle.dump({
        'model': model,
        'label_encoders': label_encoders,
        'target_encoder': target_encoder
    }, f)

print(f"🎉 Model and encoders saved successfully at: {model_path}")
