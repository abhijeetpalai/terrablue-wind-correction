import os
import numpy as np
import pandas as pd

# IMPORT FILE PATHS FROM CONFIG

from config import RAW_DATA_PATH, PROCESSED_DATA_PATH

 # FUNCTION TO ASSIGN SEASON BASED ON MONTH

def get_season(month):
    if month in [12, 1, 2]:
        return "winter"
    elif month in [3, 4, 5]:
        return "summer"
    elif month in [6, 7, 8, 9]:
        return "monsoon"
    else:
        return "post_monsoon"


# MAIN FUNCTION

def main():
    os.makedirs("../data/processed", exist_ok=True)

    df = pd.read_csv(RAW_DATA_PATH)  # LOAD RAW DATASET

    df["time"] = pd.to_datetime(df["time"])  # CONVERT TIME COLUMN TO DATETIME FORMAT

    # REMOVE MISSING VALUES
    df = df.dropna()

     # FEATURE ENGINEERING

    df["hour"] = df["time"].dt.hour # Extract hour from datetime
    df["month"] = df["time"].dt.month  # Extract month from datetime
    df["dayofyear"] = df["time"].dt.dayofyear  # Extract day number in year
    df["season"] = df["month"].apply(get_season)   # Create season column

     # WIND DIRECTION TRANSFORMATION

    
    df["forecast_dir_rad"] = np.deg2rad(df["forecast_wind_direction"]) # Convert wind direction from degrees to radians
    df["forecast_dir_sin"] = np.sin(df["forecast_dir_rad"])  # Convert circular direction into sine component
    df["forecast_dir_cos"] = np.cos(df["forecast_dir_rad"]) # Convert circular direction into cosine component

    # TARGET VARIABLE CREATION

     # Forecast error
    # Positive value  -> forecast underestimated wind
    # Negative value  -> forecast overestimated wind


    df["speed_error"] = df["actual_wind_speed"] - df["forecast_wind_speed"]

    df.to_csv(PROCESSED_DATA_PATH, index=False)  # SAVE PROCESSED DATASET
 
    print("Processed data saved:", PROCESSED_DATA_PATH)

# RUN MAIN FUNCTION

if __name__ == "__main__":
    main()