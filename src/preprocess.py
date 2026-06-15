

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Drop race column and duplicates
    df = df.drop(columns=['race'], errors='ignore')
    df = df.drop_duplicates()

    # Replace '?' with NaN in categorical columns
    cat_cols = [col for col in df.columns if df[col].dtype == 'O']
    for col in cat_cols:
        df[col] = df[col].replace('?', pd.NA)

    # Fill NaN in categorical columns with mode
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


def cap_outliers(df: pd.DataFrame, col: str) -> pd.DataFrame:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = np.clip(df[col], lower, upper)
    return df


def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        col for col in df.select_dtypes(include=[np.number]).columns
        if col not in ['education.num']
    ]
    for col in numeric_cols:
        df = cap_outliers(df, col)
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    # Drop text education column (keep education.num)
    df = df.drop(columns=['education'], errors='ignore')

    # Label encode binary columns
    le = LabelEncoder()
    for col in ['sex', 'income']:
        df[col] = le.fit_transform(df[col])

    # One-hot encode multi-category columns
    multi_cat_cols = ['workclass', 'marital.status', 'occupation', 'relationship', 'native.country']
    df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)

    return df


def reduce_memory_usage(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        col_type = df[col].dtype

        if set(df[col].dropna().unique()).issubset({0, 1}):
            df[col] = df[col].astype(bool)
            continue

        if np.issubdtype(col_type, np.number):
            c_min, c_max = df[col].min(), df[col].max()
            if np.issubdtype(col_type, np.integer):
                if c_min >= 0:
                    if c_max < 255:
                        df[col] = df[col].astype(np.uint8)
                    elif c_max < 65535:
                        df[col] = df[col].astype(np.uint16)
                    else:
                        df[col] = df[col].astype(np.uint32)
                else:
                    if np.iinfo(np.int8).min < c_min < np.iinfo(np.int8).max:
                        df[col] = df[col].astype(np.int8)
                    elif np.iinfo(np.int16).min < c_min < np.iinfo(np.int16).max:
                        df[col] = df[col].astype(np.int16)
                    else:
                        df[col] = df[col].astype(np.int32)
            else:
                df[col] = df[col].astype(np.float32)

    return df


def preprocess(path: str) -> tuple:
    df = load_data(path)
    df = clean_data(df)
    df = handle_outliers(df)
    df = encode_features(df)
    df = reduce_memory_usage(df)

    X = df.drop(columns=['income'])
    y = df['income']
    return X, y
