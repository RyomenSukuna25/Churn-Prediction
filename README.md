# Customer Churn Prediction

Predict telecom customer churn using Logistic Regression, Random Forest, and Gradient Boosting.

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset
#    → https://www.kaggle.com/datasets/blastchar/telco-customer-churn
#    → Place CSV in:  data/WA_Fn-UseC_-Telco-Customer-Churn.csv

# 3a. Run as script
python main.py

# 3b. OR open notebook
jupyter notebook notebooks/churn_analysis.ipynb
```

## Project Structure

```
churn_project/
├── data/                         ← Put Kaggle CSV here
├── notebooks/
│   └── churn_analysis.ipynb      ← Main notebook (use for practical)
├── src/
│   ├── preprocess.py             ← Load, clean, encode, split
│   ├── train.py                  ← Model training + tuning
│   └── visualize.py              ← All plots
├── outputs/                      ← Charts saved here (auto-created)
├── models/                       ← Saved model .pkl (auto-created)
├── main.py                       ← Single script entry point
├── requirements.txt
└── README.md
```

## Models Used
| Model | Description |
|---|---|
| Logistic Regression | Baseline linear classifier |
| Random Forest | Ensemble of decision trees |
| Gradient Boosting | Sequential boosting ensemble |
| RF Tuned | GridSearchCV optimized RF |

## Metrics
- Accuracy, ROC-AUC, 5-fold Cross-Validation
- Confusion Matrix, ROC Curve, Feature Importance
