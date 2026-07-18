import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    return pd.read_csv(path)

def clean_data(df):
    df = df.drop_duplicates()

    numeric_cols = df.select_dtypes(include='number').columns

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    return df

def scale_features(df, features):
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[features])
    return scaled_data