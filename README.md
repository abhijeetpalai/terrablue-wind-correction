# Wind Forecast Bias Correction for Autonomous Drones

## Problem Statement

Weather forecast models often produce biased wind predictions.

For example:

- wind speed may be overpredicted in valleys
- wind speed may be underpredicted in mountainous regions

This project develops a machine learning model to correct these forecast errors using historical weather data.

The objective is to improve raw wind forecasts across different terrain types and temporal conditions using data-driven bias correction techniques.


## Project Objective

The main objectives of this project are:

- collect historical forecast and observed weather data
- analyse terrain-based forecast bias
- build a machine learning correction model
- improve wind-speed prediction accuracy
- evaluate model performance using multiple metrics
- study operational use for autonomous drone systems

---

## Data Sources

Two Open-Meteo APIs were used:

| Data | Purpose |
|---|---|
| Historical Forecast API | Raw forecast prediction |
| Historical Weather API (ERA5) | Actual observed weather |

### Collected Variables

- wind speed
- wind direction
- hourly timestamps

### Time Period

```text
1 January 2025 – 31 December 2025
```

## Study Locations and Terrain Types

Ten Indian cities were selected across different terrain categories.

| Terrain Type | Locations |
|---|---|
| Coastal | Mumbai, Chennai |
| Mountain | Shimla, Leh |
| Plains | Delhi, Lucknow |
| Desert | Jaisalmer, Bikaner |
| Tropical | Kochi, Guwahati |

---

## Why These Locations?

The selected cities provide:

- geographical diversity
- different atmospheric conditions
- varying terrain effects on wind behaviour

This helps analyse terrain-dependent forecast bias.

## Data Preprocessing

The following preprocessing steps were performed:

- timestamp alignment
- missing-value removal
- terrain tagging
- location encoding
- temporal feature extraction
- wind-direction transformation

---

## Temporal Features

Extracted features:

- hour
- month
- season
- day of year

---

## Wind Direction Transformation

Wind direction is circular in nature.

To avoid discontinuity issues, direction was converted into:

- `wind_dir_sin`
- `wind_dir_cos`

using sine and cosine transformation.

## Exploratory Data Analysis (EDA)

EDA was performed to understand forecast behaviour and error patterns.

### Analysis Performed

- wind-speed distribution
- forecast vs actual comparison
- error distribution
- terrain-wise error analysis
- hourly error trends
- monthly error trends

## Key EDA Observations

### Terrain Dependence

Forecast bias strongly depends on terrain type.

### Observations

- mountain regions showed the highest forecast error
- coastal regions had unstable wind behaviour
- plains regions showed lower forecasting error

### Quantitative Evidence

- higher RMSE was observed in mountain terrain
- lower bias was observed in plains locations
- the correction model improved predictions across all terrain categories

### Temporal Dependence

Forecast bias also depends on time and season.

### Observations

- daytime hours showed larger forecast deviation
- monthly variation in error was observed
- seasonal atmospheric changes affected prediction quality

### Quantitative Evidence

- hourly RMSE varied across the day
- November showed slightly higher error than December
- corrected forecasts reduced temporal variability

## Machine Learning Model

### Selected Model

Random Forest Regressor

---

## Why Random Forest?

Random Forest was chosen because:

- wind behaviour is nonlinear
- terrain and weather interactions are complex
- model handles mixed features effectively
- robust against noise and outliers
- captures nonlinear forecast bias patterns

---

## Target Variable

The model predicts forecast error:

```text
speed_error =
actual_wind_speed − forecast_wind_speed
```

Corrected forecast:

```text
corrected_wind_speed =
forecast_wind_speed + predicted_error
```

---

## Input Features

The model used:

- forecast wind speed
- wind direction
- hour
- month
- season
- terrain category
- location
- day of year

---

## Validation Methodology

A temporal train-test split was used.

| Dataset | Period |
|---|---|
| Training | Jan 2025 – Oct 2025 |
| Testing | Nov 2025 – Dec 2025 |

This prevents future data leakage.

---

## Evaluation Metrics

The model was evaluated using:

| Metric | Meaning |
|---|---|
| RMSE | Large error penalty |
| MAE | Average absolute error |
| Bias | Systematic over/under prediction |

---

## Final Results

| Metric | Raw Forecast | Corrected Forecast |
|---|---|---|
| RMSE | 1.019 m/s | 0.706 m/s |
| MAE | 0.800 m/s | 0.543 m/s |
| Bias | 0.523 m/s | 0.064 m/s |

---

## Improvement Summary

- RMSE significantly reduced
- MAE reduced
- systematic bias almost removed

The correction model improved prediction quality across all terrain types.

---

## Operational Deployment for Autonomous Drones

If deployed on a drone flying across mixed terrain, the model should adapt dynamically using real-time atmospheric measurements.

### Additional Useful Data

- elevation
- pressure
- humidity
- gust speed
- land-cover information
- surface roughness
- onboard sensor observations
- vertical wind profiles

### Possible Improvements

- terrain-specific correction models
- real-time model updating
- route segmentation by terrain type
- online atmospheric learning during flight

---

## Failure Case Analysis

Some challenging situations still remained.

### Limitations

- extreme wind events had larger residual error
- coastal and tropical regions remained difficult
- rapid atmospheric changes were harder to predict
- high-speed wind events showed stronger nonlinear behaviour

---


## Project Structure

```text
terrablue-wind-correction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── figures/
│
├── notebooks/
│   └── EDA.ipynb
│
├── src/
│   ├── config.py
│   ├── locations.py
│   ├── fetch_data.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── plots.py
│
├── predictions.csv
├── requirements.txt
└── README.md
```
---

## Reproducibility

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Complete Workflow

```bash
python fetch_data.py

python preprocess.py

python train_model.py

python evaluate.py

python plots.py
```

---

## Conclusion

This project developed a machine learning–based wind forecast bias correction framework for autonomous drone applications.

The Random Forest model successfully reduced forecasting error and systematic bias across multiple terrain categories.

The results show that:

- terrain significantly affects forecast bias
- temporal behaviour influences prediction quality
- machine learning can effectively correct systematic weather forecast errors

This framework can support future intelligent drone-navigation and real-time atmospheric correction systems.