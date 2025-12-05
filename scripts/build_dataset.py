# scripts/build_dataset.py
import os
import cv2
import numpy as np
import pandas as pd

DATA_DIR = "../dataset"  # run this script from scripts/ (or adjust path)
OUT_CSV = "../data.csv"

def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.resize(img, (200, 200))             # standard size
    # OpenCV reads BGR
    b, g, r = img.mean(axis=0).mean(axis=0)       # average B, G, R
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness = gray.mean()                      # brightness / turbidity proxy

    # optional: simple green ratio (helps detect algae)
    total = (r + g + b) + 1e-6
    green_ratio = g / total

    return {
        "R": float(r),
        "G": float(g),
        "B": float(b),
        "brightness": float(brightness),
        "green_ratio": float(green_ratio)
    }

def build():
    rows = []
    for label in ["clean", "normal", "polluted"]:
        folder = os.path.join(DATA_DIR, label)
        if not os.path.isdir(folder):
            print("Missing folder:", folder)
            continue
        for fname in os.listdir(folder):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(folder, fname)
            feat = extract_features(path)
            if feat is None:
                print("Could not read", path); continue
            feat["label"] = label
            feat["filename"] = path
            rows.append(feat)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print("Saved", OUT_CSV)
    print(df.head())

if __name__ == "__main__":
    build()
