import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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

    col_chart, col_text = st.columns([1.1, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(5, 3))
        class_counts.plot(kind="bar", ax=ax, color="steelblue")
        ax.set_title("Number of Users per Addiction Level")
        ax.set_xlabel("Addiction Level")
        ax.set_ylabel("Count")
        plt.xticks(rotation=0)
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        st.write(
            "This bar chart shows how many users are in each `Addiction_Level` group: "
            "**Moderate (450)**, **Low (420)**, **High (360)**, and **Severe (270)**. "
            "No single group is too small or too big compared to the others. "
            "Because all four groups have enough data, our model can learn every class fairly."
        )


# =============================================================================
# TAB 2: DATA VISUALIZATION
# =============================================================================
with tab2:
    st.header("Data Visualization")

    # List of numeric predictive columns (excluding User_ID and Mental_Wellbeing_Score)
    numeric_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c != "Mental_Wellbeing_Score"
    ]

    # --- Chart 1: Box Plot ---
    st.subheader("1. Box Plot Across Addiction Levels")
    box_var = st.selectbox("Choose a numeric variable:", numeric_cols, index=numeric_cols.index("FOMO_Score"))

    col1, col2 = st.columns([1.1, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.boxplot(data=df, x="Addiction_Level", y=box_var, order=order, ax=ax)
        ax.set_title(f"{box_var} by Addiction Level")
        ax.set_xlabel("Addiction Level")
        ax.set_ylabel(box_var)
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        st.write(
            f"This box plot shows the values of **{box_var}** for each addiction level from Low to Severe. "
            "For important features like `FOMO_Score` and `Daily_Usage_Hours`, the middle line (median) "
            "gets higher as the addiction level increases. However, the boxes for neighboring groups "
            "still share many similar values, so the model needs to look at more than one feature to make a good prediction."
        )

    st.divider()

    # --- Chart 2: Histogram ---
    st.subheader("2. Histogram of a Numeric Variable")
    hist_var = st.selectbox("Choose a variable for the histogram:", numeric_cols, index=numeric_cols.index("Daily_Usage_Hours"))

    col3, col4 = st.columns([1.1, 1])
    with col3:
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.histplot(data=df, x=hist_var, bins=20, kde=True, color="steelblue", ax=ax)
        ax.set_title(f"Distribution of {hist_var}")
        ax.set_xlabel(hist_var)
        ax.set_ylabel("Count")
        st.pyplot(fig)
        plt.close(fig)
    with col4:
        st.write(
            f"This histogram shows how the values of **{hist_var}** are spread across all 1,500 users. "
            "It helps us see where most users are and whether there are very high or very low values. "
            "In usage columns like `Daily_Usage_Hours`, a small number of users have very high hours. "
            "Because of this, using the **median** to fill missing values in Tab 3 is better than using the average (mean)."
        )

    st.divider()

    # --- Chart 3: Scatter Plot ---
    st.subheader("3. Scatter Plot Coloured by Addiction Level")
    sc_col1, sc_col2 = st.columns(2)
    x_var = sc_col1.selectbox("X-axis:", numeric_cols, index=numeric_cols.index("Daily_Usage_Hours"))
    y_var = sc_col2.selectbox("Y-axis:", numeric_cols, index=numeric_cols.index("Scroll_Without_Purpose"))

    col5, col6 = st.columns([1.1, 1])
    with col5:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        sns.scatterplot(data=df, x=x_var, y=y_var, hue="Addiction_Level", hue_order=order, alpha=0.6, s=25, ax=ax)
        ax.set_title(f"{x_var} vs {y_var}")
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        ax.legend(title="Level", fontsize=8, title_fontsize=8)
        st.pyplot(fig)
        plt.close(fig)
    with col6:
        st.write(
            f"This scatter plot shows **{x_var}** and **{y_var}** together, with a different colour for each addiction level. "
            "Users with **High** and **Severe** addiction are seen more often in the upper-right area, "
            "where both values are higher, while **Low** users appear more in the lower-left. "
            "Because the colours are mixed together, we cannot separate the classes with a single straight line, "
            "so a model like Random Forest is a good choice."
        )
