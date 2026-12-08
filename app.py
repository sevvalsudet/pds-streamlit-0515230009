import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# Page title in the browser tab
st.set_page_config(page_title="Social Media Addiction App", layout="wide")


# Load dataset (cached so Streamlit does not re-read the CSV on every click)
@st.cache_data
def load_data():
    return pd.read_csv("data/social_media.csv")


# Train a leakage-free Random Forest Pipeline (cached so it trains only once)
@st.cache_resource
def train_model(data):
    X = data.drop(columns=["User_ID", "Mental_Wellbeing_Score", "Addiction_Level"])
    y = data["Addiction_Level"]

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # All preprocessing is fitted on X_train only inside the Pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Compute feature importances on the training set and group one-hot columns back
    ohe = model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
    all_names = num_cols + list(ohe.get_feature_names_out(cat_cols))
    raw_imp = pd.Series(model.named_steps["classifier"].feature_importances_, index=all_names)

    grouped = {}
    for col in num_cols:
        grouped[col] = raw_imp[col]
    for col in cat_cols:
        grouped[col] = raw_imp[raw_imp.index.str.startswith(f"{col}_")].sum()

    importance_df = (
        pd.DataFrame({"Feature": grouped.keys(), "Importance": grouped.values()})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    return model, X_train, X_test, y_train, y_test, y_pred, acc, importance_df


df = load_data()
model, X_train, X_test, y_train, y_test, y_pred, accuracy, importance_df = train_model(df)
error_rate = 1 - accuracy

# Sidebar: keep model performance always visible beside Tab 5 and Tab 6
with st.sidebar:
    st.header("Model Performance")
    st.write("**Model:** Random Forest")
    st.metric("Test Accuracy", f"{accuracy * 100:.2f}%")
    st.metric("Test Error Rate", f"{error_rate * 100:.2f}%")
    st.caption("Evaluated on 300 unseen test users (20% split).")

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


# =============================================================================
# TAB 3: DATA PRE-PROCESSING
# =============================================================================
with tab3:
    st.header("Data Pre-processing")

    st.info(
        "**Data Leakage Note:** Here in Tab 3, we show these steps on the full dataset to explain "
        "how the data changes. In Tab 5, all data-dependent steps (imputation and encoding) are "
        "fitted only on the **training set** inside a scikit-learn `Pipeline`."
    )

    # Separate predictors (exclude ID, co-target score, and target)
    X_raw = df.drop(columns=["User_ID", "Mental_Wellbeing_Score", "Addiction_Level"])
    cat_cols = X_raw.select_dtypes(exclude="number").columns.tolist()

    # --- Step 1: Missing Value Imputation ---
    st.subheader("1. Missing Value Detection & Imputation")
    st.write(
        "The dataset has missing values in 21 predictor columns, and scikit-learn models cannot train "
        "with empty cells. We fill numeric columns with the **median** (less affected by extreme values) "
        "and categorical columns with the **most frequent value (mode)**."
    )

    missing_before = X_raw.isna().sum()
    missing_before = missing_before[missing_before > 0].sort_values(ascending=False)

    # Create a cleaned copy to demonstrate before vs after
    X_clean = X_raw.copy()
    for col in numeric_cols:
        X_clean[col] = X_clean[col].fillna(X_clean[col].median())
    for col in cat_cols:
        X_clean[col] = X_clean[col].fillna(X_clean[col].mode()[0])

    missing_after = X_clean[missing_before.index].isna().sum()

    b1, a1 = st.columns(2)
    with b1:
        st.markdown("**Before Imputation**")
        st.dataframe(missing_before.rename("Missing Count"), height=240)
    with a1:
        st.markdown("**After Imputation**")
        st.dataframe(missing_after.rename("Missing Count"), height=240)

    st.divider()

    # --- Step 2: Encoding Categorical Variables ---
    st.subheader("2. Encoding Categorical Variables (One-Hot Encoding)")
    st.write(
        "Eight predictor columns contain text categories such as `Gender`, `Occupation`, and `Primary_Platform`. "
        "Machine learning models require numeric inputs, so we use **One-Hot Encoding** to turn each category "
        "into a 0/1 column without creating a false numeric order."
    )

    X_encoded_demo = pd.get_dummies(X_clean[cat_cols], dtype=int)

    b2, a2 = st.columns(2)
    with b2:
        st.markdown(f"**Before Encoding ({len(cat_cols)} text columns)**")
        st.dataframe(X_clean[cat_cols].head(5))
    with a2:
        st.markdown(f"**After One-Hot Encoding ({X_encoded_demo.shape[1]} binary columns)**")
        st.dataframe(X_encoded_demo.head(5))

    st.divider()

    # --- Step 3: Correlation Analysis & Heatmap ---
    st.subheader("3. Correlation Analysis (Numeric Variables)")
    corr = X_clean[numeric_cols].corr()

    hm_col, hm_text = st.columns([1.4, 1])
    with hm_col:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
        ax.set_title("Correlation Heatmap of Numeric Predictors")
        st.pyplot(fig)
        plt.close(fig)
    with hm_text:
        st.write(
            "This heatmap shows how strongly each pair of numeric variables is correlated. "
            "All off-diagonal values are close to zero, which means there are no strongly "
            "correlated or redundant pairs. Because of this, we keep all numeric predictors "
            "and do not need PCA."
        )

    st.divider()

    # --- Step 4: Scale Check ---
    st.subheader("4. Scale Check (Normalization Decision)")
    scale_df = X_raw[numeric_cols].agg(["min", "max", "mean", "std"]).T.round(2)

    sc_table, sc_text = st.columns([1.2, 1])
    with sc_table:
        st.dataframe(scale_df, height=280)
    with sc_text:
        st.write(
            "**Decision: Normalization is not needed for our model.**\n\n"
            "The numeric columns have different value ranges (for example, `Notifications_Per_Day` "
            "is between 5 and 165, while score columns are between 0 and 10). However, in Tab 5 we "
            "use a **Random Forest** classifier. Because tree-based models split each feature "
            "independently, they are not sensitive to different scales. (If we used kNN, scaling "
            "would be necessary because kNN relies on distances.)"
        )


# =============================================================================
# TAB 4: FEATURE IMPORTANCE & SELECTION
# =============================================================================
with tab4:
    st.header("Feature Importance & Selection")

    st.write(
        "To see which variables matter most for predicting `Addiction_Level`, we use "
        "**Random Forest Feature Importance** (`feature_importances_`, `random_state=42`) "
        "calculated strictly on the **training set** to avoid data leakage. "
        "This method fits our dataset well because it works with both numeric and one-hot "
        "encoded categorical variables together."
    )

    top15 = importance_df.head(15)

    fi_chart, fi_table = st.columns([1.3, 1])
    with fi_chart:
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        sns.barplot(data=top15, x="Importance", y="Feature", color="steelblue", ax=ax)
        ax.set_title("Top 15 Most Important Features (Training Set)")
        ax.set_xlabel("Importance Score")
        ax.set_ylabel("")
        st.pyplot(fig)
        plt.close(fig)
    with fi_table:
        st.markdown("**All 27 Features (Sorted)**")
        st.dataframe(
            importance_df.assign(Importance=importance_df["Importance"].round(4)),
            height=340,
        )

    st.subheader("Interpretation")
    top5_text = ", ".join(f"`{f}`" for f in importance_df["Feature"].head(5))
    bottom3_text = ", ".join(f"`{f}`" for f in importance_df["Feature"].tail(3))
    st.write(
        f"The most important predictors are {top5_text}. This makes sense for our problem and "
        "matches what we saw in the Tab 2 box plots: addiction level depends mainly on compulsive "
        "usage habits and psychological feelings (such as FOMO, mindless scrolling, and daily hours) "
        f"rather than basic personal traits. The least important variables are {bottom3_text}. "
        "Because importance is spread fairly evenly across many features without one dominant column, "
        "we keep all 27 predictors in our final model."
    )


# =============================================================================
# TAB 5: CLASSIFICATION MODEL
# =============================================================================
with tab5:
    st.header("Classification Model")

    col_left, col_right = st.columns([1.4, 1])

    with col_left:
        st.subheader("Model Setup & Choice")
        st.markdown("""
        - **Train / Test Split:** We split the dataset into **80% training (1,200 rows)** and
          **20% test (300 rows)** using `random_state=42` and `stratify=y` so all four classes
          keep the same proportions.
        - **Leakage-Free Pipeline:** Median imputation, mode imputation, and one-hot encoding
          are placed inside a scikit-learn `Pipeline` and fitted **only on the training set**.
          The test set is transformed with those training statistics.
        - **Normalization:** As decided in Tab 3 (Scale Check), normalization is not needed
          because Random Forest is tree-based and does not depend on feature scales.
        - **Why Random Forest?** Our dataset has 27 mixed numeric and categorical features.
          Distance-based kNN struggles when there are many columns after one-hot encoding,
          whereas **Random Forest** handles mixed features and non-linear relationships much better.
        """)

        st.subheader("Confusion Matrix (Test Set)")
        cm = confusion_matrix(y_test, y_pred, labels=order)
        fig, ax = plt.subplots(figsize=(4.8, 3.6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=order)
        disp.plot(cmap="Blues", ax=ax, colorbar=False)
        ax.set_title("Random Forest — Test Set Predictions")
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        st.subheader("Test Set Results")
        st.metric("Accuracy", f"{accuracy * 100:.2f}%")
        st.metric("Error Rate (1 - Accuracy)", f"{error_rate * 100:.2f}%")

        st.info(
            "In a 4-class problem, random guessing gives **25.0%** accuracy and always choosing "
            "the largest class (`Moderate`) gives **30.0%**. Our leakage-free Random Forest reaches "
            "**50.0%** accuracy on unseen test users. As the confusion matrix shows, most mistakes "
            "happen between neighboring levels (such as `Moderate` and `High`), which is normal "
            "for self-reported survey data."
        )
