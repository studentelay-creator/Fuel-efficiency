import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# -----------------------------
# Domain-Specific Cleaning
# -----------------------------
def robust_preprocessing(df, df_val=None, df_test=None):

    df = df.copy()

    # Drop irrelevant or high-missing columns
    df.drop(columns=["Electric range (km)", "z (Wh/km)", "r"], errors='ignore', inplace=True)

    # Rename target column consistently
    df.rename(columns={"Fuel consumption ": "Fuel consumption"}, inplace=True)
    if df_val is not None:
        df_val.rename(columns={"Fuel consumption ": "Fuel consumption"}, inplace=True)
    if df_test is not None:
        df_test.rename(columns={"Fuel consumption ": "Fuel consumption"}, inplace=True)

    # Zero out emissions and fuel for electric vehicles
    df.loc[df["Ft"] == "electric", ["ec (cm3)", "Erwltp (g/km)", "Fuel consumption", "ep (KW)"]] = 0

    # Remove unwanted fuel types
    rem_row = ['e85', 'diesel/electric', 'ng', 'hydrogen', 'PETROL', 'PETROL/ELECTRIC', 'DIESEL']
    df = df[~df['Ft'].isin(rem_row)]

    # General mean imputation
    for col in ["ec (cm3)", "ep (KW)", "m (kg)", "Ewltp (g/km)", "Mt"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mean())

    # Conditional imputation
    def fix_null_with_condition(df, ref_col, ref_val, target_col):
        df.loc[(df[ref_col] == ref_val) & (df[target_col].isnull()), target_col] = 0
        return df

    def fuel_impute_mean_values(df, ref_col, ref_val, target_col):
        mean_val = df[target_col].mean(skipna=True)
        df.loc[(df[ref_col] == ref_val) & (df[target_col].isnull()), target_col] = mean_val
        return df

    df = fix_null_with_condition(df, "Ft", "petrol/electric", "Fuel consumption")

    for fuel, col in [
        ("petrol", "Erwltp (g/km)"), ("petrol", "Fuel consumption"),
        ("diesel", "Erwltp (g/km)"), ("diesel", "Fuel consumption"),
        ("lpg", "Erwltp (g/km)"), ("lpg", "Fuel consumption"),
        ("petrol/electric", "Erwltp (g/km)")
    ]:
        df = fuel_impute_mean_values(df, "Ft", fuel, col)

    return df

# -----------------------------
# Sklearn-Compatible Pipeline
# -----------------------------
def build_preprocessing_pipeline(df, use_scaling=True):
  
    excluded = ['Fuel consumption', 'log_Fuel consumption', 'Ewltp (g/km)']
    df = df.drop(columns=[col for col in excluded if col in df.columns], errors='ignore')

    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = df.select_dtypes(include=['object', 'category']).columns.tolist()

    scaler = StandardScaler() if use_scaling else 'passthrough'
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', scaler)
    ])

    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

    print(f"Preprocessing {len(numeric_features)} numeric and {len(categorical_features)} categorical features.")
    return preprocessor

# -----------------------------
# Pipeline Utilities
# -----------------------------
def save_pipeline(pipeline, path='artifacts/preprocessor.pkl'):
    joblib.dump(pipeline, path)
    print(f"Saved preprocessing pipeline to {path}")

def load_pipeline(path='artifacts/preprocessor.pkl'):
    return joblib.load(path)

