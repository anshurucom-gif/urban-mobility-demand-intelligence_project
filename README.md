# Urban Mobility Demand Intelligence 🚲

An end-to-end machine learning project that explores hourly bike-sharing demand, builds predictive models, and presents the results through an interactive Streamlit dashboard.

**Live dashboard:** https://urban-mobility-demand-intelligenceproject-x6cw7prrj9enrkjv9sht.streamlit.app/  
**GitHub repository:** https://github.com/anshurucom-gif/urban-mobility-demand-intelligence_project

---

## 1. Business Problem

Bike-sharing operators need to understand when demand is likely to increase so they can plan bicycle availability and operations more effectively. This project analyses historical hourly rental data to identify demand patterns and estimate the number of rentals under different calendar and weather conditions.

The project focuses on two machine learning tasks:

- **Regression:** estimate the number of hourly bike rentals.
- **Classification:** categorize hourly demand into Low, Medium, and High levels.

The model outputs are analytical estimates based on historical data; they are not a live operational forecast.

## 2. Dataset

The project uses the **UCI Bike Sharing Dataset**, specifically the hourly hour.csv data.

- 17,379 hourly records
- 17 original columns
- Target variable: cnt (total bike rentals)

The dataset includes calendar information, weather conditions, and normalized temperature, humidity, and wind-speed measurements.

Dataset source: [UCI Machine Learning Repository — Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

### Data preparation

- Parsed the date field and sorted records chronologically.
- Excluded casual and registered because their sum equals the target cnt, which would cause target leakage.
- Excluded instant, which is a record identifier rather than a useful predictive feature.
- Used a chronological 80/20 train-test split without shuffling.
- Applied preprocessing through a scikit-learn pipeline: one-hot encoding for categorical features and standard scaling for numerical features.

## 3. Feature Engineering

Additional features were created to capture useful time patterns:

- is_weekend: identifies Saturday and Sunday.
- peak_hour: identifies the commute-related hours 07:00–09:00 and 17:00–19:00.
- Cyclical hour features (hour_sin and hour_cos) were explored to represent the circular nature of time.
- Demand levels (Low, Medium, High) were created using training-set quantile boundaries for the classification task.

The deployed prediction form derives the weekend and peak-hour features from the selected day and hour.

## 4. Exploratory Data Analysis — Key Findings

The exploratory analysis highlighted several patterns:

- Demand has prominent peaks around 8 AM and 5 PM.
- Demand patterns differ between working days and non-working days.
- Fall showed the highest average demand among the seasons in the analysed data.
- Temperature and feels-like temperature showed strong relationships with rental demand.
- Weather conditions are associated with changes in hourly demand.

These findings describe patterns in the historical dataset and should not be interpreted as proof of causation.

## 5. Machine Learning Approach

### Regression

Models explored included:

- Mean baseline
- Linear Regression
- Ridge and Lasso Regression
- Decision Tree Regressor
- Random Forest Regressor

The Random Forest model was tuned using time-series cross-validation. The final selected configuration was:

- n_estimators = 300
- max_depth = 20
- min_samples_leaf = 3

**Final tuned Random Forest regression results on the chronological test set:**

| Metric | Result |
|---|---:|
| MAE | 58.52 |
| RMSE | 86.06 |
| R² | 0.8476 |

For context, the initial Random Forest model achieved MAE 61.51, RMSE 90.03, and R² 0.8333 on the test set.

### Classification

Hourly demand was grouped into three classes: Low, Medium, and High. Classification models were evaluated, and Random Forest was tuned using time-series cross-validation.

**Tuned Random Forest classification results:**

| Metric | Result |
|---|---:|
| Accuracy | 0.8372 |
| Macro Precision | 0.8202 |
| Macro Recall | 0.8343 |
| Macro F1-score | 0.8240 |

The Medium demand class was more difficult to distinguish than the Low and High classes, indicating overlap between neighbouring demand levels.

### Dimensionality Reduction

- **PCA (Principal Component Analysis):** used as an unsupervised dimensionality-reduction technique. 35 components retained at least 95% of the variance in the processed feature space. The reduced representation did not outperform the original feature set in the evaluated classification task.
- **LDA (Linear Discriminant Analysis):** explored as a supervised dimensionality-reduction technique for the three demand classes. It provided a lower-dimensional representation but did not outperform the best original-feature Random Forest classification result.

### Evaluation and validation

Regression performance was assessed using MAE, RMSE, and R². Classification performance was assessed using accuracy, precision, recall, F1-score, and ROC-AUC where applicable. Chronological splitting and time-series cross-validation were used to better respect the time order of the observations.

## 6. Business Interpretation

The results suggest several operational considerations for a bike-sharing service:

1. **Commuter-hour readiness:** plan bicycle availability around the morning and evening demand peaks.
2. **Calendar-aware planning:** account for differences between working and non-working days.
3. **Seasonal planning:** consider the higher observed demand during Fall in this dataset.
4. **Weather-aware planning:** include weather and temperature conditions when estimating demand.

These are data-informed planning considerations, not causal conclusions.

## 7. Interactive Streamlit Dashboard

The deployed dashboard includes:

- Season filters
- Business overview metrics
- Hourly demand trend
- Seasonal demand comparison
- Demand by weather condition
- Working-day versus non-working-day comparison
- An interactive form that uses the trained Random Forest pipeline to estimate hourly rentals

**Open the live app:** https://urban-mobility-demand-intelligenceproject-x6cw7prrj9enrkjv9sht.streamlit.app/

The prediction interface currently offers 2011 and 2012 because those are the years represented in the training dataset. The model should not be treated as a validated predictor for later years.

## 8. Repository Structure

~~~text
urban-mobility-demand-intelligence_project/
├── app.py
├── bike_sharing_clean.csv
├── bike_demand_model.joblib
├── Project overview.png
├── Prediction dashboard.png
├── prediction results.png
├── requirements.txt
└── README.md
~~~

- app.py — Streamlit dashboard and prediction interface.
- bike_sharing_clean.csv — cleaned dataset used by the dashboard.
- bike_demand_model.joblib — trained regression pipeline loaded by the app.
- requirements.txt — Python dependencies.
- README.md — project documentation.

## 9. Run the Project Locally

Use Python 3.12 for the environment configured for the deployed app.

1. Clone the repository:

   ~~~bash
   git clone https://github.com/anshurucom-gif/urban-mobility-demand-intelligence_project.git
   cd urban-mobility-demand-intelligence_project
   ~~~

2. (Recommended) Create and activate a virtual environment:

   **Windows**
   ~~~bash
   python -m venv .venv
   .venv\Scripts\activate
   ~~~

   **macOS / Linux**
   ~~~bash
   python -m venv .venv
   source .venv/bin/activate
   ~~~

3. Install dependencies:

   ~~~bash
   pip install -r requirements.txt
   ~~~

4. Start the dashboard:

   ~~~bash
   streamlit run app.py
   ~~~

The app expects bike_sharing_clean.csv and bike_demand_model.joblib in the repository root.

## 10. Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib / Seaborn for exploratory analysis and visualizations
- Scikit-learn for preprocessing, modelling, dimensionality reduction, and evaluation
- Joblib for model persistence
- Streamlit for the interactive dashboard
- GitHub for version control and project hosting
- Streamlit Community Cloud for deployment

## 11. Limitations and Next Steps

- The source data covers 2011 and 2012; predictions for later years are outside the model's validated time range.
- Weather and environmental inputs in the dataset are normalized values, so the dashboard labels them accordingly.
- The model is trained on historical patterns and may not capture structural changes in demand, fleet size, pricing, or local events.
- Future improvements could include testing on more recent data, monitoring prediction error over time, and incorporating operational variables such as station-level availability.

---

## Project Status

The end-to-end workflow, model evaluation, and deployed dashboard have been completed as a portfolio project. The repository documents the analysis and provides the interactive application for exploration.

## 12. Dashboard Screenshots

### Project Overview

![Urban Mobility Demand Intelligence — project overview](Project%20overview.png)

### Prediction Interface

![Bike demand prediction interface](Prediction%20dashboard.png)

### Prediction Result

![Example hourly bike rental prediction](prediction%20results.png)

## 13. End-to-End Project Workflow

The workflow below summarizes the progression from the original hourly dataset to model evaluation and the deployed dashboard.

```mermaid
flowchart TD
    A["UCI Bike Sharing Hourly Dataset"] --> B["Data Quality Checks and Cleaning"]
    B --> C["Exploratory Data Analysis"]
    C --> D["Feature Engineering"]
    D --> E["Chronological Train-Test Split"]
    E --> F["Preprocessing Pipeline<br/>One-Hot Encoding + Scaling"]
    F --> G["Model Development"]

    G --> H["Regression Models"]
    G --> I["Classification Models"]

    H --> J["Random Forest Regressor Tuning"]
    I --> K["Demand Classes<br/>Low / Medium / High"]
    K --> L["Classification Evaluation<br/>Accuracy, Precision, Recall, F1"]

    G --> M["Dimensionality Reduction Experiments<br/>PCA and LDA"]
    J --> N["Regression Evaluation<br/>MAE, RMSE, R²"]
    L --> O["Compare Model Performance"]
    M --> O
    N --> O

    J --> P["Save Trained Regression Pipeline"]
    P --> Q["Streamlit Dashboard"]
    Q --> R["Interactive Hourly Demand Prediction"]
    Q --> S["Exploratory Dashboard Visualizations"]
```

