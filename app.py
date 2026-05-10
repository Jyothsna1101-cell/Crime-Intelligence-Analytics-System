import streamlit as st
import pandas as pd
import folium
import re
import pickle

from folium.plugins import HeatMap
from streamlit_folium import st_folium
from nltk.corpus import stopwords

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Crime Intelligence Analytics System",
    page_icon="🚔",
    layout="wide"
)

# =====================================================
# LOAD DATASET
# =====================================================

df = pd.read_csv("data/processed/cleaned_crime_data.csv")

# =====================================================
# FILE UPLOAD FEATURE
# =====================================================

uploaded_file = st.sidebar.file_uploader(
    "Upload Crime Dataset",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

# =====================================================
# LOAD ML MODEL
# =====================================================

with open("models/crime_model.pkl", "rb") as file:

    model = pickle.load(file)

with open("models/label_encoder.pkl", "rb") as file:

    label_encoder = pickle.load(file)

# =====================================================
# MAIN TITLE
# =====================================================

st.title("🚔 Crime Intelligence Analytics System")

st.subheader("AI-Powered Crime Analysis Dashboard")

st.write("""
This system performs:

- Crime Data Analysis
- Crime Hotspot Detection
- Machine Learning Predictions
- FIR NLP Analysis
- Interactive Visualizations
""")

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Home",
        "EDA",
        "Hotspot Analysis",
        "ML Prediction",
        "FIR Analyzer"
    ]
)

# =====================================================
# HOME PAGE
# =====================================================

if page == "Home":

    st.header("📊 Dashboard Overview")

    st.write("""
    Welcome to the Crime Intelligence Analytics System.

    This dashboard helps analyze:
    - Crime trends
    - Dangerous areas
    - Crime categories
    - FIR reports
    """)

    # =========================
    # METRIC CARDS
    # =========================

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Crimes",
        len(df)
    )

    col2.metric(
        "Crime Types",
        df["Primary Type"].nunique()
    )

    col3.metric(
        "Areas",
        df["Block"].nunique()
    )

    st.subheader("Dataset Shape")

    st.write(df.shape)

    st.subheader("Dataset Columns")

    st.write(df.columns)

# =====================================================
# EDA PAGE
# =====================================================

elif page == "EDA":

    st.header("📈 Crime Data Analysis")

    # Dataset Preview
    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    # Crime Type Distribution
    st.subheader("Top Crime Types")

    crime_counts = df["Primary Type"].value_counts().head(10)

    st.bar_chart(crime_counts)

    # Monthly Crime Trend
    st.subheader("Monthly Crime Trend")

    monthly_crime = df["Month"].value_counts().sort_index()

    st.line_chart(monthly_crime)

    # Hourly Crime Trend
    st.subheader("Hourly Crime Frequency")

    hourly_crime = df["Hour"].value_counts().sort_index()

    st.bar_chart(hourly_crime)

# =====================================================
# HOTSPOT ANALYSIS PAGE
# =====================================================

elif page == "Hotspot Analysis":

    st.header("🗺 Crime Hotspot Analysis")

    # Remove missing coordinates
    map_df = df.dropna(
        subset=["Latitude", "Longitude"]
    )

    # Create map
    crime_map = folium.Map(
        location=[
            map_df["Latitude"].mean(),
            map_df["Longitude"].mean()
        ],
        zoom_start=10
    )

    # Heatmap data
    heat_data = map_df[
        ["Latitude", "Longitude"]
    ].values.tolist()

    # Add heatmap
    HeatMap(heat_data).add_to(crime_map)

    # Display map
    st_folium(
        crime_map,
        width=1200,
        height=600
    )

# =====================================================
# ML PREDICTION PAGE
# =====================================================

elif page == "ML Prediction":

    st.header("🤖 Crime Prediction System")

    st.write("""
    Predict possible crime category
    using Machine Learning.
    """)

    # User Inputs
    month = st.slider(
        "Select Month",
        1,
        12,
        1
    )

    day = st.slider(
        "Select Day",
        1,
        31,
        1
    )

    hour = st.slider(
        "Select Hour",
        0,
        23,
        12
    )

    # Predict Button
    if st.button("Predict Crime Type"):

        # Create input dataframe
        input_data = pd.DataFrame({
            "Month": [month],
            "Day": [day],
            "Hour": [hour]
        })

        # Prediction
        prediction = model.predict(input_data)

        # Decode prediction
        predicted_crime = label_encoder.inverse_transform(
            prediction
        )

        # Output
        st.success(
            f"Predicted Crime Type: {predicted_crime[0]}"
        )

# =====================================================
# FIR ANALYZER PAGE
# =====================================================

elif page == "FIR Analyzer":

    st.header("📝 FIR NLP Analyzer")

    st.write("""
    Enter FIR or crime report text below.
    """)

    # User Input
    user_text = st.text_area(
        "Enter FIR Text",
        height=200
    )

    # Analyze Button
    if st.button("Analyze FIR"):

        if user_text.strip() == "":

            st.warning("Please enter FIR text.")

        else:

            # Lowercase
            text = user_text.lower()

            # Remove punctuation
            clean_text = re.sub(
                r'[^a-zA-Z0-9\s]',
                '',
                text
            )

            # Tokenization
            tokens = clean_text.split()

            # Stopwords
            stop_words = set(
                stopwords.words('english')
            )

            filtered_tokens = [
                word for word in tokens
                if word not in stop_words
            ]

            # Crime Keywords
            crime_keywords = [
                "robbery",
                "theft",
                "assault",
                "burglary",
                "murder"
            ]

            detected_crime = None

            for word in filtered_tokens:

                if word in crime_keywords:
                    detected_crime = word

            # Weapon Keywords
            weapon_keywords = [
                "knife",
                "gun",
                "rod",
                "pistol"
            ]

            detected_weapon = None

            for word in filtered_tokens:

                if word in weapon_keywords:
                    detected_weapon = word

            # Time Keywords
            time_keywords = [
                "midnight",
                "morning",
                "evening",
                "night"
            ]

            detected_time = None

            for word in filtered_tokens:

                if word in time_keywords:
                    detected_time = word

            # Location Extraction
            location_pattern = r'near\s([A-Za-z\s]+?)\sat'

            location_match = re.search(
                location_pattern,
                text
            )

            location = None

            if location_match:

                location = location_match.group(1)

            # =========================
            # FINAL OUTPUT
            # =========================

            st.subheader("Analysis Result")

            st.success(f"Crime Type : {detected_crime}")

            st.success(f"Weapon Used : {detected_weapon}")

            st.success(f"Time Info : {detected_time}")

            st.success(f"Location : {location}")