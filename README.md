# Social Media Addiction & Digital Wellbeing Classifier

**Course:** Programming for Data Science — Term Project  
**Student Name:** [Adın Soyadın]  
**Student Number:** 0515230009  
**Live Streamlit App:** [Streamlit Community Cloud linkini yayınladıktan sonra buraya yapıştır]  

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
   git clone https://github.com/<your-username>/pds-streamlit-0515230009.git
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

- **Tool Used:** Google Gemini / Antigravity AI Assistant.
- **How It Was Used:** Used as a learning and development assistant to verify dataset suitability, structure the 6-tab Streamlit layout, write a leakage-free scikit-learn `Pipeline`, troubleshoot Streamlit deprecation warnings, and draft the `README.md` structure.
- **Verification:** All generated code and analytical outputs were tested locally with `streamlit run app.py`, checked for runtime errors and data leakage, and reviewed to ensure full understanding of each pre-processing, visualization, and modeling step.
