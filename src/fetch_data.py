import os
import requests
import pandas as pd

# IMPORT PROJECT CONFIGURATIONS
# Import all locations with latitude, longitude, and terrain info


from locations import LOCATIONS
from config import START_DATE, END_DATE, FORECAST_URL, ACTUAL_URL, RAW_DATA_PATH


# FUNCTION TO FETCH DATA FROM OPEN-METEO API

def fetch_data(url, lat, lon):
    params = {
        "latitude": lat,       
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": "wind_speed_10m,wind_direction_10m",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }

    
    if url == FORECAST_URL:
        params["models"] = "gfs_global"

    response = requests.get(url, params=params, timeout=60)     # Send API request
    response.raise_for_status()      # Raise error if request fails
    data = response.json()     # Convert API response to JSON format

# Convert JSON data into Pandas DataFrame

    df = pd.DataFrame({
        "time": data["hourly"]["time"],
        "wind_speed_10m": data["hourly"]["wind_speed_10m"],
        "wind_direction_10m": data["hourly"]["wind_direction_10m"],
    })

    return df


# MAIN FUNCTION

def main():
    os.makedirs("../data/raw", exist_ok=True)

    all_data = []

    # Loop through all locations

    for loc in LOCATIONS:
        print(f"Fetching {loc['name']}...")

        

        forecast = fetch_data(FORECAST_URL, loc["lat"], loc["lon"])  # Fetch forecast wind data
        actual = fetch_data(ACTUAL_URL, loc["lat"], loc["lon"])         # Fetch actual observed wind data

        # Rename forecast columns

        forecast = forecast.rename(columns={
            "wind_speed_10m": "forecast_wind_speed",
            "wind_direction_10m": "forecast_wind_direction",
        })

        # Rename actual columns

        actual = actual.rename(columns={
            "wind_speed_10m": "actual_wind_speed",
            "wind_direction_10m": "actual_wind_direction",
        })

         # Merge forecast and actual data using time column

        merged = pd.merge(forecast, actual, on="time", how="inner")
 
         # Add location information
        merged["location"] = loc["name"]
        merged["latitude"] = loc["lat"]
        merged["longitude"] = loc["lon"]
        merged["terrain"] = loc["terrain"]

        all_data.append(merged)

    final_df = pd.concat(all_data, ignore_index=True)  # Combine all locations into one dataframe
    final_df.to_csv(RAW_DATA_PATH, index=False)    # Save raw dataset as CSV
 
    print("Raw data saved:", RAW_DATA_PATH)


if __name__ == "__main__":
    main()