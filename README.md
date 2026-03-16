# Fake Social Media Accounts Detection

A machine learning pipeline to detect fake social media accounts using behavioral features and multiple classification algorithms, deployed as an interactive Streamlit web application.

## Results

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| **Random Forest** | **89.1%** | **0.900** | **0.936** |
| Decision Tree | 86.4% | 0.877 | 0.872 |
| Logistic Regression | 82.4% | 0.846 | 0.882 |
| SVM | 82.0% | 0.846 | 0.890 |

- **5-Fold Cross Validation (Random Forest):** 90.16% ± 1.03%
- **Recall on Fake Accounts:** 97.6%
- **Dataset:** 5,000 balanced records (2,500 real, 2,500 fake)

## Pipeline Overview

1. **Data Loading** — Merged real and fake user datasets (2,500 each)
2. **Preprocessing** — Missing value imputation, dropping irrelevant columns
3. **Outlier Handling** — Winsorization (1%–99% clipping)
4. **Feature Engineering** — 5 behavioral features (followers-per-friend ratio, activity score, popularity score, favourites-per-status, friends-per-status)
5. **Model Training** — 4 classifiers benchmarked with 5-fold cross-validation
6. **Evaluation** — Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
7. **Deployment** — Streamlit web app with real-time prediction

## Tech Stack

- Python
- Scikit-learn
- Pandas, NumPy
- Streamlit
- Matplotlib, Seaborn
- Joblib
- Jupyter Notebook

## Key Highlights

- Benchmarked **4 ML classifiers** — Random Forest selected as best with **0.936 ROC-AUC**
- Engineered **5 behavioral features** on top of 11 base features
- Achieved **97.6% recall** on fake account detection — minimizing missed fakes
- Deployed **Streamlit app** with persistent CSV prediction logging
- All 4 models serialized via Joblib for production use

## Files

| File | Description |
|---|---|
| `Fake_social_media_acount_detection.ipynb` | Full ML pipeline — EDA, feature engineering, training, evaluation |
| `streamlit_app.py` | Interactive web app for real-time fake account prediction |
| `random_forest.joblib` | Best performing serialized model |
| `logistic_regression.joblib` | Serialized Logistic Regression model |
| `decision_tree.joblib` | Serialized Decision Tree model |
| `svm_model.joblib` | Serialized SVM model |
| `prediction_history.csv` | Logged prediction history |
| `requirements.txt` | Python dependencies |

## How to Run
```bash
# Clone the repo
git clone https://github.com/vshnu07/Fake-Social-Media-Accounts-Detection.git
cd Fake-Social-Media-Accounts-Detection

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run streamlit_app.py
```

## Author

**Golla Vishnu** — [GitHub](https://github.com/vshnu07) · [LinkedIn](https://linkedin.com/in/golla-vishnu)
