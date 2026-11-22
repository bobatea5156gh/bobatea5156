
# Household Appliance Energy Consumption Prediction

## Dataset Description

This project uses the Appliances Energy Prediction dataset, a real-world dataset containing 19,735 observations and 29 columns.

The dataset contains measurements of household appliance energy consumption, indoor temperature, humidity, and outdoor weather conditions.

## Features and Target

- **Target:** Appliances — household appliance energy consumption (Wh).
- **lights:** Lighting energy consumption (Wh).
- **T1–T9:** Temperature measurements from different areas of the house.
- **RH_1–RH_9:** Relative humidity measurements from different areas.
- **T_out:** Outdoor temperature.
- **Press_mm_hg:** Atmospheric pressure.
- **RH_out:** Outdoor relative humidity.
- **Windspeed:** Wind speed.
- **Visibility:** Outdoor visibility.
- **Tdewpoint:** Dew point temperature.
- **date:** Measurement timestamp.
- **rv1, rv2:** Random variables included in the original dataset.

## Engineering Problem

Predicting household appliance energy consumption is an important energy engineering problem. Accurate predictions can support energy management, demand forecasting, and energy efficiency improvements.

## Proposed Machine Learning Methods

The project will compare Linear Regression, Random Forest Regression, and Gradient Boosting Regression to predict appliance energy consumption.

Model performance will be evaluated using MAE, RMSE, and R².

## Dataset Source and Availability

**Dataset Name:** Appliances Energy Prediction

**Original Researcher:** Luis M. Candanedo

**Original Dataset Repository:** UCI Machine Learning Repository

**Dataset URL:**
https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction

**Original Research Paper:**
Candanedo, L. M., Feldheim, V., and Deramaix, D. (2017).
"Data driven prediction models of energy use of appliances in a low-energy house."
Energy and Buildings, 140, 81–97.

**DOI:** https://doi.org/10.1016/j.enbuild.2017.01.083

The dataset contains energy consumption measurements collected from a low-energy residential building in Belgium. Measurements were recorded approximately every 10 minutes over 4.5 months.

The dataset is publicly available through the UCI Machine Learning Repository. The file used in this project is energydata_complete.csv.
