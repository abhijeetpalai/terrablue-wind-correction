import joblib
import pandas as pd

# IMPORT MACHINE LEARNING MODULES

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error

# IMPORT FILE PATHS

from config import PROCESSED_DATA_PATH, MODEL_PATH

# INPUT FEATURES USED FOR TRAINING

FEATURES = [
    "forecast_wind_speed",  # Forecast wind speed
    "forecast_dir_sin",
    "forecast_dir_cos",
    "hour",
    "month",
    "dayofyear",
    "location",
    "terrain",
    "season",
]
 # TARGET VARIABLE
TARGET = "speed_error"  # Model predicts forecast error

# MAIN FUNCTION

def main():
    
    df = pd.read_csv(PROCESSED_DATA_PATH)  # LOAD PROCESSED DATASET
    df["time"] = pd.to_datetime(df["time"])   # Convert time column into datetime format

    # TRAIN-TEST SPLIT

    # Training data:
    # Data before November 2025

    # Testing data:
    # Data from November 2025 onward

    train_df = df[df["time"] < "2025-11-01"]
    test_df = df[df["time"] >= "2025-11-01"]

    # INPUT FEATURES AND TARGETS

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

     # FEATURE TYPES

    categorical_features = ["location", "terrain", "season"]  # Categorical features

    # Numerical features
    numeric_features = [
        "forecast_wind_speed",
        "forecast_dir_sin",
        "forecast_dir_cos",
        "hour",
        "month",
        "dayofyear",
    ]

    # PREPROCESSING PIPELINE
     
    # OneHotEncoder converts text categories into numbers
    # handle_unknown="ignore" prevents errors for unseen values

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features),
    ])

     
    # RANDOM FOREST MODEL

    model = RandomForestRegressor(
        n_estimators=200,  # Number of trees
        max_depth=15,  # Maximum depth of each tree
        random_state=42,   # Reproducible results
        n_jobs=-1  # Use all CPU cores
    )

    # CREATE FULL MACHINE LEARNING PIPELINE

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    # TRAIN MODEL

    pipeline.fit(X_train, y_train)

    pred_error = pipeline.predict(X_test)  # PREDICT FORECAST ERROR
    
    # MODEL EVALUATION

    rmse = mean_squared_error(y_test, pred_error) ** 0.5
    mae = mean_absolute_error(y_test, pred_error)

    print("Residual Prediction RMSE:", rmse)
    print("Residual Prediction MAE:", mae)

    joblib.dump(pipeline, MODEL_PATH)  # SAVE TRAINED MODEL

    print("Model saved:", MODEL_PATH)


# RUN MAIN FUNCTION
if __name__ == "__main__":
    main()