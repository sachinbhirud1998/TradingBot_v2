import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import json

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import resample

# =========================
# CONFIG (FIXED FOR YOUR DATA)
# =========================

DATA_PATH    = 'final_labeled_data_v6.csv'
DATETIME_COL = 'timestamp'

FEATURES = [
    'rsi_14_15m',
    'atr_pct',
    'ema_dist_pct',
    'rsi_slope',
    'lower_wick_ratio',
    'upper_wick_ratio',
    'regime_score',
]

TARGET = 'label'

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15

BALANCE_MODE = 'equal'   # IMPORTANT

CONFIDENCE_THRESHOLD = 0.60

K_RANGE  = range(3, 18, 2)
CV_FOLDS = 5

OUTPUT_DIR = 'knn_artifacts_v2'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# LOAD
# =========================

def load(path):
    df = pd.read_csv(path, parse_dates=[DATETIME_COL])
    df = df.sort_values(DATETIME_COL).reset_index(drop=True)
    df[FEATURES] = df[FEATURES].ffill().bfill()

    print("\nFull Label Distribution:")
    print(df[TARGET].value_counts())
    return df

# =========================
# SPLIT
# =========================

def time_split(df):
    n  = len(df)
    t1 = int(n * TRAIN_RATIO)
    t2 = int(n * (TRAIN_RATIO + VAL_RATIO))
    return df.iloc[:t1], df.iloc[t1:t2], df.iloc[t2:]

# =========================
# BALANCE
# =========================

def balance(df):
    buy  = df[df[TARGET] == 1]
    sell = df[df[TARGET] == -1]
    hold = df[df[TARGET] == 0]

    minority = min(len(buy), len(sell))

    buy_s  = resample(buy,  replace=False, n_samples=minority, random_state=42)
    sell_s = resample(sell, replace=False, n_samples=minority, random_state=42)
    hold_s = resample(hold, replace=False, n_samples=minority, random_state=42)

    df_bal = pd.concat([buy_s, sell_s, hold_s]).sort_index()

    print("\nBalanced Distribution:")
    print(df_bal[TARGET].value_counts())

    return df_bal

# =========================
# SCALE
# =========================

def scale(X_train, X_val, X_test):
    scaler = RobustScaler()
    scaler.fit(X_train)

    return scaler, scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

# =========================
# FIND K
# =========================

def find_k(X, y):
    tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
    best_k, best_score = 5, 0

    print("\nK Selection:")
    for k in K_RANGE:
        model = KNeighborsClassifier(n_neighbors=k, weights='distance')
        scores = cross_val_score(model, X, y, cv=tscv, scoring='f1_macro')
        score = scores.mean()

        print(f"k={k} → {score:.4f}")

        if score > best_score:
            best_score = score
            best_k = k

    print(f"\nBest k: {best_k}")
    return best_k

# =========================
# EVALUATION (RAW + FILTERED)
# =========================

def evaluate(model, X, y, name):
    preds = model.predict(X)
    probs = model.predict_proba(X)
    conf  = probs.max(axis=1)

    print(f"\n{name} RAW:")
    print(classification_report(y, preds))

    filtered_preds = np.where(conf >= CONFIDENCE_THRESHOLD, preds, 0)

    print(f"\n{name} FILTERED (threshold={CONFIDENCE_THRESHOLD}):")
    print(classification_report(y, filtered_preds))

    cm = confusion_matrix(y, filtered_preds)
    print("\nConfusion Matrix:")
    print(cm)

# =========================
# MAIN
# =========================

def main():
    df = load(DATA_PATH)

    train, val, test = time_split(df)

    train_bal = balance(train)

    X_train = train_bal[FEATURES].values
    y_train = train_bal[TARGET].values

    X_val = val[FEATURES].values
    y_val = val[TARGET].values

    X_test = test[FEATURES].values
    y_test = test[TARGET].values

    scaler, X_train_s, X_val_s, X_test_s = scale(X_train, X_val, X_test)

    k = find_k(X_train_s, y_train)

    model = KNeighborsClassifier(n_neighbors=k, weights='distance')
    model.fit(X_train_s, y_train)

    evaluate(model, X_val_s, y_val, "Validation")
    evaluate(model, X_test_s, y_test, "Test")

    joblib.dump(model, os.path.join(OUTPUT_DIR, "knn_model.pkl"))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))

    print("\n✅ Model Saved")

if __name__ == "__main__":
    main()