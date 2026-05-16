import os
import pandas as pd
import matplotlib.pyplot as plt

# IMPORT FILE PATHS
from config import PREDICTIONS_PATH, FIGURES_DIR

# MAIN FUNCTION
def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    df = pd.read_csv(PREDICTIONS_PATH) # LOAD PREDICTIONS DATA
    df["time"] = pd.to_datetime(df["time"])  # Convert time column into datetime format

    # CALCULATE FORECAST ERRORS


    # Raw forecast error
    # Positive -> overprediction
    # Negative -> underprediction

    df["raw_error"] = df["forecast_wind_speed"] - df["actual_wind_speed"]
    df["corrected_error"] = df["corrected_wind_speed"] - df["actual_wind_speed"] # Corrected forecast error

    # EXTRACT TIME FEATURES

    df["hour"] = df["time"].dt.hour  # Extract hour from datetime
    df["month"] = df["time"].dt.month   # Extract month from datetime

    # PLOT 1 : BIAS BY TERRAIN

    terrain_bias = df.groupby("terrain")[["raw_error", "corrected_error"]].mean()

    # Create bar chart
    terrain_bias.plot(kind="bar")
    plt.title("Bias by Terrain")
    plt.ylabel("Mean Error")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/bias_by_terrain.png")
    plt.close()

    # PLOT 2 : RMSE BY LOCATION

    location_rmse = df.groupby("location").apply(
        lambda x: ((x["corrected_wind_speed"] - x["actual_wind_speed"]) ** 2).mean() ** 0.5
    )

    location_rmse.plot(kind="bar")
    plt.title("Corrected RMSE by Location")
    plt.ylabel("RMSE")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/rmse_by_location.png")
    plt.close()

    # PLOT 3 : ERROR BY HOUR
   
    hourly_error = df.groupby("hour")[["raw_error", "corrected_error"]].mean()

    hourly_error.plot()
    plt.title("Error by Hour")
    plt.ylabel("Mean Error")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/error_by_hour.png")
    plt.close()
   
    # PLOT 4 : ERROR BY MONTH

    monthly_error = df.groupby("month")[["raw_error", "corrected_error"]].mean()

    monthly_error.plot(kind="bar")
    plt.title("Error by Month")
    plt.ylabel("Mean Error")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/error_by_month.png")
    plt.close()

   # PLOT 5 : RAW VS CORRECTED SCATTER PLOT

    plt.scatter(
        df["actual_wind_speed"],
        df["forecast_wind_speed"],
        alpha=0.4,
        label="Raw Forecast"
    )

    plt.scatter(
        df["actual_wind_speed"],
        df["corrected_wind_speed"],
        alpha=0.4,
        label="Corrected Forecast"
    )

    plt.xlabel("Actual Wind Speed")
    plt.ylabel("Predicted Wind Speed")
    plt.title("Raw vs Corrected Wind Speed")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/raw_vs_corrected_scatter.png")
    plt.close()

    print("Plots saved in figures folder")

# RUN MAIN FUNCTION
if __name__ == "__main__":
    main()