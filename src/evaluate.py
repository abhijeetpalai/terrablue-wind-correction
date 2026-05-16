import joblib
import pandas as pd

# IMPORT EVALUATION METRICS
from sklearn.metrics import mean_squared_error, mean_absolute_error

# IMPORT CONFIG FILE PATHS
from config import PROCESSED_DATA_PATH, MODEL_PATH, PREDICTIONS_PATH
from train_model import FEATURES # Import feature list used during training

# FUNCTION TO CALCULATE EVALUATION METRICS
def metrics(actual, predicted):
    rmse = mean_squared_error(actual, predicted) ** 0.5   # Root Mean Squared Error
    mae = mean_absolute_error(actual, predicted)   # Mean Absolute Error

    # Mean Bias
    # Positive -> overprediction
    # Negative -> underprediction

    bias = (predicted - actual).mean()

    return rmse, mae, bias

# MAIN FUNCTION
def main():

    # LOAD PROCESSED DATA
    df = pd.read_csv(PROCESSED_DATA_PATH)
    df["time"] = pd.to_datetime(df["time"])     # Convert time column into datetime format

    # SELECT TEST DATA
    # Use only data from November 2025 onward

    test_df = df[df["time"] >= "2025-11-01"].copy()

    # LOAD TRAINED MODEL
    model = joblib.load(MODEL_PATH)

    # PREDICT FORECAST ERROR

    predicted_error = model.predict(test_df[FEATURES])

    # APPLY BIAS CORRECTION

    # Corrected forecast
    # Corrected value =
    # Original forecast + predicted error

    test_df["corrected_wind_speed"] = (
        test_df["forecast_wind_speed"] + predicted_error
    )

    test_df["corrected_wind_direction"] = test_df["forecast_wind_direction"]
    
    # EVALUATE RAW FORECAST

    raw_rmse, raw_mae, raw_bias = metrics(
        test_df["actual_wind_speed"],
        test_df["forecast_wind_speed"]
    )

    # EVALUATE CORRECTED FORECAST
    corr_rmse, corr_mae, corr_bias = metrics(
        test_df["actual_wind_speed"],
        test_df["corrected_wind_speed"]
    )
  
    # PRINT RESULTS

    print("\nRaw Forecast:")
    print("RMSE:", raw_rmse)
    print("MAE :", raw_mae)
    print("Bias:", raw_bias)

    print("\nCorrected Forecast:")
    print("RMSE:", corr_rmse)
    print("MAE :", corr_mae)
    print("Bias:", corr_bias)

     # TERRAIN-WISE PERFORMANCE
    print("\nTerrain-wise Corrected RMSE:")
    for terrain, group in test_df.groupby("terrain"):
        rmse, mae, bias = metrics(
            group["actual_wind_speed"],
            group["corrected_wind_speed"]
        )
        print(terrain, "RMSE:", rmse, "MAE:", mae, "Bias:", bias)

     # SELECT OUTPUT COLUMNS
    output_cols = [
        "time",
        "location",
        "latitude",
        "longitude",
        "terrain",
        "forecast_wind_speed",
        "actual_wind_speed",
        "corrected_wind_speed",
        "forecast_wind_direction",
        "actual_wind_direction",
        "corrected_wind_direction",
    ]

    # SAVE FINAL PREDICTIONS
    test_df[output_cols].to_csv(PREDICTIONS_PATH, index=False)

    print("\npredictions.csv saved")

# RUN MAIN FUNCTION
if __name__ == "__main__":
    main()