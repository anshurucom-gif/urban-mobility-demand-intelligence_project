
import os
import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Urban Mobility Demand Intelligence",
    page_icon="🚲",
    layout="wide"
)

st.title("🚲 Urban Mobility Demand Intelligence")

st.markdown(
    """
    An interactive dashboard to analyse bike-sharing demand
    and predict hourly rental demand using a trained
    Random Forest machine learning model.
    """
)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():
    data = pd.read_csv("bike_sharing_clean.csv")

    if "dteday" in data.columns:
        data["dteday"] = pd.to_datetime(data["dteday"])

    return data


try:
    df = load_data()
except Exception as e:
    st.error(f"Unable to load the dataset: {e}")
    st.stop()


required_columns = ["cnt", "hr", "season"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(f"Missing dataset columns: {missing_columns}")
    st.stop()


# --------------------------------------------------
# 3. LOAD TRAINED ML MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("bike_demand_model.joblib")


model = None
model_error = None

if os.path.exists("bike_demand_model.joblib"):
    try:
        model = load_model()
    except Exception as e:
        model_error = str(e)
else:
    model_error = "bike_demand_model.joblib was not found in the repository."


# --------------------------------------------------
# 4. DASHBOARD FILTERS
# --------------------------------------------------

season_names = {
    1: "Spring",
    2: "Summer",
    3: "Fall",
    4: "Winter"
}

df["season_name"] = (
    df["season"]
    .map(season_names)
    .fillna(df["season"].astype(str))
)

st.sidebar.header("Dashboard Filters")

selected_seasons = st.sidebar.multiselect(
    "Select seasons",
    options=sorted(df["season_name"].unique()),
    default=sorted(df["season_name"].unique())
)

filtered_df = df[
    df["season_name"].isin(selected_seasons)
].copy()

if filtered_df.empty:
    st.warning("No data available for the selected filters.")
    st.stop()


# --------------------------------------------------
# 5. BUSINESS OVERVIEW
# --------------------------------------------------

st.subheader("Business Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Rentals",
        f"{filtered_df['cnt'].sum():,.0f}"
    )

with col2:
    st.metric(
        "Average Hourly Rentals",
        f"{filtered_df['cnt'].mean():,.0f}"
    )

with col3:
    peak_hour = (
        filtered_df.groupby("hr")["cnt"]
        .mean()
        .idxmax()
    )

    st.metric(
        "Peak Demand Hour",
        f"{int(peak_hour):02d}:00"
    )


st.divider()


# --------------------------------------------------
# 6. HOURLY DEMAND PATTERN
# --------------------------------------------------

st.subheader("Hourly Demand Pattern")

hourly_demand = (
    filtered_df.groupby("hr")["cnt"]
    .mean()
    .reindex(range(24))
)

st.line_chart(hourly_demand)


# --------------------------------------------------
# 7. SEASONAL DEMAND
# --------------------------------------------------

st.subheader("Demand by Season")

seasonal_demand = (
    filtered_df.groupby("season_name")["cnt"]
    .mean()
    .sort_values(ascending=False)
)

st.bar_chart(seasonal_demand)


# --------------------------------------------------
# 8. WEATHER DEMAND
# --------------------------------------------------

if "weathersit" in filtered_df.columns:

    st.subheader("Demand by Weather Condition")

    weather_demand = (
        filtered_df.groupby("weathersit")["cnt"]
        .mean()
    )

    st.bar_chart(weather_demand)


# --------------------------------------------------
# 9. WORKING DAY VS NON-WORKING DAY
# --------------------------------------------------

if "workingday" in filtered_df.columns:

    st.subheader("Working Day vs Non-Working Day")

    working_demand = (
        filtered_df.groupby("workingday")["cnt"]
        .mean()
    )

    working_demand.index = [
        "Non-working day" if x == 0 else "Working day"
        for x in working_demand.index
    ]

    st.bar_chart(working_demand)


# --------------------------------------------------
# 10. BIKE DEMAND PREDICTION
# --------------------------------------------------

st.divider()

st.header("🔮 Bike Demand Prediction")

st.markdown(
    """
    Enter the expected conditions below to estimate
    the number of bike rentals for one hour.
    
    The prediction is generated using the trained
    Random Forest regression pipeline.
    """
)

if model is None:

    st.error(
        "The prediction model could not be loaded. "
        "The dashboard charts are still available."
    )

    st.code(model_error)

    st.info(
        "Check the Streamlit Cloud app logs for the "
        "underlying model-loading error."
    )

else:

    st.success("Prediction model loaded successfully.")

    with st.form("prediction_form"):

        st.subheader("Time and Calendar Details")

        col1, col2, col3 = st.columns(3)

        with col1:
            season = st.selectbox(
                "Season",
                options=[1, 2, 3, 4],
                format_func=lambda x: season_names[x]
            )

        with col2:
            year = st.selectbox(
                "Year",
                options=[2011, 2012]
            )

        with col3:
            month = st.selectbox(
                "Month",
                options=list(range(1, 13)),
                format_func=lambda x: pd.Timestamp(
                    month=x, day=1, year=2020
                ).strftime("%B")
            )

        col1, col2, col3 = st.columns(3)

        with col1:
            hour = st.selectbox(
                "Hour",
                options=list(range(24)),
                format_func=lambda x: f"{x:02d}:00"
            )

        with col2:
            weekday = st.selectbox(
                "Day of Week",
                options=list(range(7)),
                format_func=lambda x: [
                    "Sunday", "Monday", "Tuesday",
                    "Wednesday", "Thursday",
                    "Friday", "Saturday"
                ][x]
            )

        with col3:
            holiday = st.selectbox(
                "Is it a Holiday?",
                options=[0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        workingday = st.selectbox(
            "Is it a Working Day?",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        st.subheader("Weather Conditions")

        col1, col2 = st.columns(2)

        with col1:
            weathersit = st.selectbox(
                "Weather Situation",
                options=[1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Clear / Few Clouds",
                    2: "Mist / Cloudy",
                    3: "Light Rain / Snow",
                    4: "Heavy Rain / Snow"
                }[x]
            )

        with col2:
            temp = st.slider(
                "Temperature (normalized)",
                min_value=0.0,
                max_value=1.0,
                value=0.50,
                step=0.01
            )

        col1, col2, col3 = st.columns(3)

        with col1:
            atemp = st.slider(
                "Feels-like Temperature (normalized)",
                min_value=0.0,
                max_value=1.0,
                value=0.50,
                step=0.01
            )

        with col2:
            humidity = st.slider(
                "Humidity (normalized)",
                min_value=0.0,
                max_value=1.0,
                value=0.50,
                step=0.01
            )

        with col3:
            windspeed = st.slider(
                "Wind Speed (normalized)",
                min_value=0.0,
                max_value=1.0,
                value=0.30,
                step=0.01
            )

        predict_button = st.form_submit_button(
            "Predict Bike Demand",
            use_container_width=True
        )

    if predict_button:

        # Create engineered features using
        # the same definitions used during training.

        is_weekend = int(weekday in [0, 6])

        peak_hour = int(
            hour in [7, 8, 9, 17, 18, 19]
        )

        # Convert calendar year to UCI dataset encoding:
        # 2011 = 0, 2012 = 1

        year_encoded = 0 if year == 2011 else 1

        # Keep the exact feature names and order
        # expected by the trained model.

        input_data = pd.DataFrame([{
            "season": season,
            "yr": year_encoded,
            "mnth": month,
            "hr": hour,
            "holiday": holiday,
            "weekday": weekday,
            "workingday": workingday,
            "weathersit": weathersit,
            "temp": temp,
            "atemp": atemp,
            "hum": humidity,
            "windspeed": windspeed,
            "is_weekend": is_weekend,
            "peak_hour": peak_hour
        }])

        try:

            prediction = model.predict(input_data)[0]

            prediction = max(0, prediction)

            st.divider()

            st.subheader("Prediction Result")

            st.metric(
                "Estimated Hourly Bike Rentals",
                f"{prediction:,.0f}"
            )

            st.caption(
                "This is a model-based estimate, not a guaranteed "
                "number of rentals."
            )

            with st.expander("View model input features"):
                st.dataframe(
                    input_data,
                    use_container_width=True
                )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )


# --------------------------------------------------
# 11. DATASET PREVIEW
# --------------------------------------------------

st.divider()

st.subheader("Dataset Preview")

st.dataframe(
    filtered_df.head(20),
    use_container_width=True
)


# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.caption(
    "Urban Mobility Demand Intelligence | "
    "Machine Learning Portfolio Project"
)

