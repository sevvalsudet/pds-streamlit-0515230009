# Social Media Addiction & Digital Wellbeing Classifier

**Course:** Programming for Data Science — Term Project  
**Student Name:** Şevval Sude Top  
**Student Number:** 0515230009  
**Live Streamlit App:** https://pds-app-0515230009git-shbfwka2rpjyqgx4benpwr.streamlit.app/  

---

## Project Overview

This interactive Streamlit web application walks through a complete, leakage-free classification workflow to predict a user's **Social Media Addiction Level** (`Low`, `Moderate`, `High`, or `Severe`) from everyday social media usage habits, psychological indicators (such as FOMO, social comparison, and mindless scrolling), and lifestyle metrics.

### Application Structure
1. **Tab 1 — Data Overview:** Problem relevance, dataset preview, shape, data types, summary statistics, and target class distribution.
2. **Tab 2 — Data Visualization:** Interactive box plot, histogram, and scatter plot with written interpretations beside each chart.
3. **Tab 3 — Data Pre-processing:** Missing value imputation (before/after), one-hot encoding of categorical features (before/after), numeric correlation heatmap, scale check decision, and data leakage prevention note.
4. **Tab 4 — Feature Importance:** Random Forest feature importances computed strictly on the training set, displayed as a sorted table and bar chart with interpretation.
5. **Tab 5 — Classification Model:** Stratified 80/20 train-test split, leakage-free scikit-learn `Pipeline` (`ColumnTransformer` + `RandomForestClassifier`), model justification, confusion matrix, and test set accuracy & error rate.
6. **Tab 6 — Make a Prediction:** Interactive user input form that applies the exact same fitted `Pipeline` to predict the user's addiction level and class probabilities alongside model reliability metrics.

---

## Dataset

- **Name:** Social Media Addiction & Mental Wellbeing Dataset
- **Creator:** Harpartap Singh (`harpartapsingh13`)
- **Source:** [Kaggle Dataset Page](https://www.kaggle.com/datasets/harpartapsingh13/social-media-addiction-and-mental-wellbeing-dataset)
- **Size:** 1,500 rows × 30 columns (27 predictive variables used after excluding `User_ID` and `Mental_Wellbeing_Score` to avoid target leakage; target variable is `Addiction_Level`).

---

## Repository Structure

```text
pds-streamlit-0515230009/
├── .streamlit/
│   └── config.toml
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── social_media.csv
```

---

## How to Run Locally

1. Clone this repository and enter the project directory:
   ```bash
   git clone https://github.com/sevvalsudet/pds-streamlit-0515230009.git
   cd pds-streamlit-0515230009
   ```
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```

---

## References

- Singh, H. (2025). *Social Media Addiction & Mental Wellbeing Dataset*. Kaggle. https://www.kaggle.com/datasets/harpartapsingh13/social-media-addiction-and-mental-wellbeing-dataset
- Streamlit Documentation: https://docs.streamlit.io
- Scikit-learn Documentation (`Pipeline`, `ColumnTransformer`, `RandomForestClassifier`): https://scikit-learn.org/stable/
- Seaborn & Matplotlib Documentation: https://seaborn.pydata.org / https://matplotlib.org

---

## AI Use Statement

- **Tool Used:** Google Gemini / Antigravity.
- **How It Was Used:** Used as a learning helper while building the project step by step, mainly to understand Streamlit components (`st.tabs`, `st.form`, `st.columns`), clarify machine learning concepts (such as data leakage, `Pipeline`, one-hot encoding, and imputation), and fix small layout and warning issues.
- **How I Checked the Output:** I built and tested the app one tab at a time on my computer (`streamlit run app.py`) and on Streamlit Community Cloud, reviewed every chart, table, and prediction result myself, and adjusted the explanations, chart sizes, and theme so that I fully understand every part of the app.
