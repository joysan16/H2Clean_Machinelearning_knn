# scripts/predict_image.py
import cv2
import joblib
import os
from pathlib import Path

# --- DYNAMIC PATH SETUP (The Fix!) ---
# 1. Get the directory where the current script (predict_image.py) is located
script_dir = Path(__file__).parent 

# 2. Define project paths relative to the script's location
# Go up one level (from 'scripts/' to the project root 'H2clean/')
project_root = script_dir.parent 

# Construct the absolute paths for all resources
MODEL_PATH = project_root / "models" / "knn_water.pkl"
SCALER_PATH = project_root / "models" / "scaler.pkl"
IMAGE_PATH = project_root / "test" / "test3.jpeg"

# Convert Path objects to strings for joblib/cv2
MODEL = str(MODEL_PATH)
SCALER = str(SCALER_PATH)
image_path = str(IMAGE_PATH) # <-- Uses the constructed absolute path

# ---------------------------------------


def extract_features_from_img(img):
    # This function remains the same
    img = cv2.resize(img, (200,200))
    b,g,r = img.mean(axis=0).mean(axis=0)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness = gray.mean()
    total = (r+g+b)+1e-6
    green_ratio = g/total
    return [r, g, b, brightness, green_ratio]


# --- MAIN EXECUTION ---
img = cv2.imread(image_path)
if img is None:
    print("Cannot read", image_path)
    # Check if the file actually exists at the computed path
    if not os.path.exists(image_path):
        print(f"Error: File does not exist at the absolute path: {image_path}")
    else:
        print("Error: File exists but cannot be read (check permissions or format).")
else:
    feat = extract_features_from_img(img)
    
    # Load model and scaler using absolute paths
    try:
        knn = joblib.load(MODEL)
        scaler = joblib.load(SCALER)
    except FileNotFoundError as e:
        print(f"Error loading model/scaler: {e}")
        exit()

    Xs = scaler.transform([feat])
    pred = knn.predict(Xs)[0]
    
    # Prediction Probability Logic
    try:
        prob = knn.predict_proba(Xs).max()
    except Exception:
        prob = None

    if prob is not None:
        print("Prediction:", pred, "| Confidence:", round(prob, 2))
        label_text = f"{pred} ({prob:.2f})"
    else:
        print("Prediction:", pred)
        label_text = str(pred)

    # Display image with label
    cv2.putText(img, label_text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()