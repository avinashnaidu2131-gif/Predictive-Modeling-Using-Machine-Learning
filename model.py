# -----------------------------
# IMPORT LIBRARIES
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# CREATE OUTPUT FOLDER
# -----------------------------
os.makedirs("outputs", exist_ok=True)

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv('data/loan_data.csv')

print("First rows:\n", df.head())

# -----------------------------
# DATA CLEANING
# -----------------------------
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].mean())

# Encode categorical columns
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

# -----------------------------
# SPLIT DATA
# -----------------------------
X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# MODEL TRAINING
# -----------------------------
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)

rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

# -----------------------------
# PREDICTIONS
# -----------------------------
rf_pred = rf_model.predict(X_test)

# -----------------------------
# EVALUATION
# -----------------------------
accuracy = accuracy_score(y_test, rf_pred)
report = classification_report(y_test, rf_pred)

print("\nRandom Forest Accuracy:", accuracy)
print("\nClassification Report:\n", report)

# -----------------------------
# SAVE RESULTS TO FILE
# -----------------------------
with open("results.txt", "w") as f:
    f.write("Random Forest Accuracy:\n")
    f.write(str(accuracy) + "\n\n")
    f.write("Classification Report:\n")
    f.write(report)

# -----------------------------
# CONFUSION MATRIX (SAVE IMAGE)
# -----------------------------
cm = confusion_matrix(y_test, rf_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# -----------------------------
# SAVE MODEL
# -----------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(rf_model, f)

print("\n✅ Model saved as model.pkl")
print("✅ Confusion matrix saved in outputs/")
print("✅ Results saved in results.txt")