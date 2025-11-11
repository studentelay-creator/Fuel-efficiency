import pandas as pd
import joblib
import time
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from preprocessor import robust_preprocessing, build_preprocessing_pipeline
from features import create_features
from eda import run_eda
from diagnostics import plot_residuals, plot_feature_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def evaluate_model(y_true, y_pred, label="Set"):
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"\n {label} Performance:")
    print(f"RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")
    return rmse, mae, r2

def split_by_guideline(df, target_col='Fuel consumption'):
    df = df.reset_index(drop=True)
    df_train = df.iloc[:700_000]
    df_val = df.iloc[700_000:900_000]
    df_live = df.iloc[900_000:]

    X_train = df_train.drop(columns=[target_col])
    y_train = df_train[target_col]

    X_val = df_val.drop(columns=[target_col])
    y_val = df_val[target_col]

    X_live = df_live.drop(columns=[target_col])
    y_live = df_live[target_col] if target_col in df_live.columns else None

    return X_train, X_val, X_live, y_train, y_val, y_live

def train_models(data_path="vehicles.csv", target_col='Fuel consumption'):
    df = pd.read_csv(data_path)
    df = robust_preprocessing(df)
    run_eda(df, target_col)
    df = create_features(df)

    X_train, X_val, X_live, y_train, y_val, y_live = split_by_guideline(df, target_col)
    preprocessor = build_preprocessing_pipeline(X_train)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)

    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=10,verbose=True, random_state=23),
        #'GradientBoosting': GradientBoostingRegressor(verbose=True,random_state=23)
    }

    for name, model in models.items():
        print(f"\n Training {name}...")
        print(f"Model Parameters: {model.get_params()}")

        start = time.time()
        model.fit(X_train_processed, y_train)
        end = time.time()
        print(f"{name} training completed in {end - start:.2f} seconds")


        evaluate_model(y_train, model.predict(X_train_processed), label=f"{name} Train")
        evaluate_model(y_val, model.predict(X_val_processed), label=f"{name} Validation")

        scores = cross_val_score(model, X_train_processed, y_train, cv=5, scoring='neg_root_mean_squared_error')
        print(f"{name} CV RMSE: {-scores.mean():.4f}")

        plot_residuals(y_val, model.predict(X_val_processed), label=f"{name} Validation")
        try:
            feature_names = preprocessor.get_feature_names_out()
        except:
            feature_names = X_train.columns

        plot_feature_importance(model, feature_names
)

        joblib.dump(model, f"artifacts/{name}_model.pkl")

    joblib.dump(preprocessor, "artifacts/preprocessor.pkl")

if __name__ == "__main__":
    train_models()