import joblib

import streamlit as st
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Urban Mobility Demand Intelligence",
    page_icon="🚲",
    layout="wide"
)

# Dashboard heading
st.title("🚲 Urban Mobility Demand Intelligence")
st.markdown(
    "An interactive dashboard to analyse bike-sharing demand "
    "and support better operational planning."
)

# Load dataset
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

# Validate required columns
required_columns = ["cnt", "hr", "season"]
missing = [col for col in required_columns if col not in df.columns]

if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

# Season labels
season_names = {
    1: "Spring",
    2: "Summer",
    3: "Fall",
    4: "Winter"
}

df["season_name"] = df["season"].map(season_names).fillna(
    df["season"].astype(str)
)

# Sidebar filters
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

# Business overview
st.subheader("Business Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Rentals", f"{filtered_df['cnt'].sum():,.0f}")

with col2:
    st.metric("Average Hourly Rentals", f"{filtered_df['cnt'].mean():,.0f}")

with col3:
    peak_hour = filtered_df.groupby("hr")["cnt"].mean().idxmax()
    st.metric("Peak Demand Hour", f"{int(peak_hour):02d}:00")

st.divider()

# Hourly demand
st.subheader("Hourly Demand Pattern")

hourly_demand = (
    filtered_df.groupby("hr")["cnt"]
    .mean()
    .reindex(range(24))
)

st.line_chart(hourly_demand)

# Seasonal demand
st.subheader("Demand by Season")

seasonal_demand = (
    filtered_df.groupby("season_name")["cnt"]
    .mean()
    .sort_values(ascending=False)
)

st.bar_chart(seasonal_demand)

# Weather analysis
if "weathersit" in filtered_df.columns:
    st.subheader("Demand by Weather Condition")

    weather_demand = (
        filtered_df.groupby("weathersit")["cnt"]
        .mean()
    )

    st.bar_chart(weather_demand)

# Working day analysis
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

# Dataset preview
st.subheader("Dataset Preview")
st.dataframe(filtered_df.head(20), use_container_width=True)

st.caption(
    "Urban Mobility Demand Intelligence | "
    "Machine Learning Portfolio Project"
)


# Load trained demand prediction model
try:
    model = joblib.load("bike_demand_model.joblib")
    st.success("Demand prediction model loaded successfully!")
except Exception as e:
    st.error(f"Unable to load prediction model: {e}")
    st.stop()
