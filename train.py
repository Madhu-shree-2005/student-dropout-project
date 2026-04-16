import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
df = pd.read_csv("data/student_dropout_risk_dataset_300_records.csv")

# Show columns
print("Columns:", df.columns)

# -------------------------------
# HANDLE MISSING VALUES
# -------------------------------
df = df.dropna()

# -------------------------------
# ENCODE CATEGORICAL COLUMNS
# -------------------------------
le = LabelEncoder()

categorical_cols = [
    "Gender",
    "Parental_Education_Level",
    "Internet_Access",
    "Extracurricular_Activities"
]

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# -------------------------------
# FEATURES & TARGET
# -------------------------------
X = df.drop("Dropout", axis=1)
y = df["Dropout"]

# -------------------------------
# TRAIN-TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# SCALING
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# MODEL TRAINING
# -------------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# -------------------------------
# PREDICTION & ACCURACY
# -------------------------------
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

print("Accuracy:", accuracy)

# -------------------------------
# SAVE MODEL
# -------------------------------
pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(scaler, open("model/scaler.pkl", "wb"))

print("✅ Model trained and saved successfully!")