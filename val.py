import pandas as pd
import joblib
from preprocessor import robust_preprocessing, load_pipeline
from features import create_features
from diagnostics import plot_residuals
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def evaluate_model(y_true, y_pred, label="Set"):
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"\n{label} Performance:")
    print(f"RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")
    return rmse, mae, r2

def split_by_guideline(df, target_col='Fuel consumption'):
    df = df.reset_index(drop=True)
    df_live = df.iloc[900_000:]
    X_live = df_live.drop(columns=[target_col])
    y_live = df_live[target_col] if target_col in df_live.columns else None
    return X_live, y_live

def validate_live_models(data_path="vehicles.csv", target_col='Fuel consumption'):
    df = pd.read_csv(data_path)
    df = robust_preprocessing(df)
    df = create_features(df)
    X_live, y_live = split_by_guideline(df, target_col)
    preprocessor = load_pipeline()
    X_live_processed = preprocessor.transform(X_live)

    for name in ['RandomForest']: #'GradientBoosting']:
        model = joblib.load(f"artifacts/{name}_model.pkl")
        y_pred = model.predict(X_live_processed)
        evaluate_model(y_live, y_pred, label=f"{name} Live")
        plot_residuals(y_live, y_pred, label=f"{name} Live")

if __name__ == "__main__":
    validate_live_models()