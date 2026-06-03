# data_utils.py
"""
This is an *easier* way of data handling
Allows control of creating customisable functions to handle the data
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from .config import EXCLUDED_COLS

TARGET_COL = "Age"

# The data is from the paper
# Find full access to the code and data here: https://osf.io/yagdh/files/osfstorage

def load_clean_dataframe(csv_path="df.csv"):
    """Load data and keep only rows with a usable target value."""
    df = pd.read_csv(csv_path)
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    return df.dropna(subset=[TARGET_COL]).reset_index(drop=True)


def load_and_preprocess_data(csv_path='df.csv'):
    """Load data and prepare features"""
    df = load_clean_dataframe(csv_path)
    
    # Select features
    feature_cols = [col for col in df.columns if col not in EXCLUDED_COLS]
    X = df[feature_cols]
    y = df[TARGET_COL]
    
    return X, y, feature_cols

def split_fold_data(X, y, train_idx, test_idx):
    """Split data for a specific fold and scale"""
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
