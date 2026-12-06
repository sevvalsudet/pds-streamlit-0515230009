import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Page title in the browser tab
st.set_page_config(page_title="Social Media Addiction App", layout="wide")


# Load dataset (cached so Streamlit does not re-read the CSV on every click)
@st.cache_data
def load_data():
    return pd.read_csv("data/social_media.csv")


df = load_data()

# Main title
st.title("Social Media Addiction & Digital Wellbeing")
st.write("This app explores social media habits and predicts a user's addiction level.")

# Create 6 tabs (we will build them one by one)
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Data Overview",
    "2. Visualization",
    "3. Pre-processing",
    "4. Feature Importance",
    "5. Classification Model",
    "6. Make a Prediction",
])

# =============================================================================
# TAB 1: DATA OVERVIEW
# =============================================================================
with tab1:
    st.header("Data Overview")

    st.markdown("""
    - **Dataset:** Social Media Addiction & Mental Wellbeing Dataset
    - **Source:** [Kaggle — Harpartap Singh](https://www.kaggle.com/datasets/harpartapsingh13/social-media-addiction-and-mental-wellbeing-dataset)
    - **Why it matters today:** Heavy social media use can harm sleep, focus, and mental health.
      Predicting addiction levels can help schools, counsellors, and users notice risky habits early.
    - **What each row represents:** One anonymized social media user.
    - **Target variable:** `Addiction_Level` (`Low`, `Moderate`, `High`, `Severe`).
    - **Predictive variables:** 27 features covering usage habits, psychology, and lifestyle.
      (`User_ID` is just an ID, and `Mental_Wellbeing_Score` is another outcome score, so we exclude both.)
    """)

    with st.expander("View all 27 predictive variables"):
        predictors = [c for c in df.columns if c not in ["User_ID", "Mental_Wellbeing_Score", "Addiction_Level"]]
        st.write(", ".join(predictors))

    st.subheader("Data Preview")
    st.dataframe(df.head(10))

    st.subheader("Shape & Data Types")
    st.write(f"Rows: **{df.shape[0]}** | Columns: **{df.shape[1]}**")
    st.dataframe(df.dtypes.astype(str).rename("Data Type"))

    st.subheader("Summary Statistics")
    st.dataframe(df.describe().round(2))

    st.subheader("Target Class Distribution")
    order = ["Low", "Moderate", "High", "Severe"]
    class_counts = df["Addiction_Level"].value_counts().reindex(order)

    col_chart, col_text = st.columns([2, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        class_counts.plot(kind="bar", ax=ax, color="steelblue")
        ax.set_title("Number of Users per Addiction Level")
        ax.set_xlabel("Addiction Level")
        ax.set_ylabel("Count")
        plt.xticks(rotation=0)
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        st.write(
            "This bar chart shows how many users belong to each `Addiction_Level` class: "
            "**Moderate (450)**, **Low (420)**, **High (360)**, and **Severe (270)**. "
            "All four classes are well represented without extreme imbalance, which makes "
            "this dataset suitable for multi-class classification."
        )
