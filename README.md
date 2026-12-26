# Customer Churn Prediction

Predicts whether a telecom customer will leave, from their contract,
services, tenure and charges. Two models are compared: logistic
regression and random forest.

## Data

Telco Customer Churn dataset — 7,043 customers, 21 columns.

- Target: `Churn` (Yes / No). Overall churn rate is **26.5%**.
- Features: tenure, monthly and total charges, contract type, internet
  service and add-ons (online security, tech support, streaming),
  payment method, paperless billing, partner/dependents, senior citizen.
- `TotalCharges` is blank for 11 customers who have just joined
  (tenure 0) and have not been charged yet. These are filled with 0.

## Method

1. One-hot encode the categorical columns (`drop_first=True`).
2. Stratified 80/20 train/test split, so the churn rate is the same in
   both sets (5,634 train / 1,409 test).
3. Standardise the three continuous features (tenure, monthly charges,
   total charges) for logistic regression, fitting the scaler on the
   training set only.
4. Train logistic regression (`max_iter=1000`) and a random forest
   (200 trees) and compare them on the test set.

## Results

Test set, 1,409 customers (374 churned, 1,035 stayed):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.806 | 0.659 | 0.559 | 0.605 | 0.842 |
| Random forest | 0.793 | 0.637 | 0.511 | 0.567 | 0.826 |

Logistic regression wins on every metric here, and it is the more
explainable model, so it is the one to use.

Confusion matrices (rows: actual, columns: predicted):

| | Logistic regression | Random forest |
|---|---|---|
| Stayed, predicted stayed | 927 | 926 |
| Stayed, predicted churned | 108 | 109 |
| Churned, predicted stayed | 165 | 183 |
| Churned, predicted churned | 209 | 191 |

Recall is the weak point: logistic regression catches 209 of 374
churners (55.9%) and misses 165. Accuracy on its own is misleading —
73.5% of customers stay, so predicting "nobody churns" already scores
0.735.

![ROC curves](charts/roc_curve.png)

![Confusion matrices](charts/confusion_matrix.png)

## What drives churn

From the logistic regression coefficients (positive = pushes churn up,
negative = pushes it down) and the random forest feature importance:

1. **Contract type.** Month-to-month customers churn at 42.7%, one-year
   at 11.3%, two-year at 2.8%. A two-year contract is the strongest
   churn reducer in the model (coefficient −1.31).
2. **Tenure.** Customers in their first year churn at 47.4%, against
   17.1% after year one (coefficient −1.26). New customers are the
   risk group.
3. **Fibre optic internet.** 41.9% churn, against 19.0% for DSL — the
   strongest churn increaser (coefficient +1.18).
4. **Electronic check payment.** 45.3% churn, against 15–19% for bank
   transfer, credit card and mailed check (coefficient +0.39).
5. **No online security / no tech support.** Churn is 41.8% without
   online security (14.6% with it) and 41.6% without tech support
   (15.2% with it).

The random forest agrees on the ranking: TotalCharges, tenure and
MonthlyCharges are the three most important features by a wide margin,
followed by electronic check payment and fibre optic internet. One
reading note: MonthlyCharges has a negative coefficient once tenure and
TotalCharges are held constant, so it should not be read on its own —
the three charges/tenure variables move together.

![Feature importance](charts/feature_importance.png)

## Project structure

```
churn-prediction/
├── churn_prediction.py      # the full pipeline: load, clean, train, evaluate
├── README.md
├── requirements.txt
├── predictions.csv          # 200 test customers: actual vs predicted churn
├── data/
│   └── Telco-Customer-Churn.csv
└── charts/
    ├── roc_curve.png
    ├── feature_importance.png
    └── confusion_matrix.png
```

`predictions.csv` is a sample of 200 test customers from the logistic
regression model, with the actual churn outcome, the predicted outcome
and the predicted churn probability.

## How to run

```bash
pip install -r requirements.txt
python3 churn_prediction.py
```

The script prints the results to the console and regenerates the charts
and `predictions.csv`. It needs only the files in this folder.

## Requirements

- pandas >= 2.0
- scikit-learn >= 1.3
- matplotlib >= 3.6
- numpy >= 1.24
