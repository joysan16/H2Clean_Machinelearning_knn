# scripts/train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib

CSV_PATH = "../data.csv"
MODEL_OUT = "../models/knn_water.pkl"
SCALER_OUT = "../models/scaler.pkl"

df = pd.read_csv(CSV_PATH)
features = ["R","G","B","brightness","green_ratio"]
X = df[features].values
y = df["label"].values

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# scale features
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# train
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_s, y_train)

# eval
y_pred = knn.predict(X_test_s)
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# save model + scaler
joblib.dump(knn, MODEL_OUT)
joblib.dump(scaler, SCALER_OUT)
print("Saved model to", MODEL_OUT)
