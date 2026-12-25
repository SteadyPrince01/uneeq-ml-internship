# Task 1: Customer Churn Prediction

**UneeQ Interns · Machine Learning Internship (Dec 2026)**
**Author:** Emmanuel Prince Ndukwe

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SteadyPrince01/uneeq-ml-internship/blob/main/01-customer-churn/Task1_Customer_Churn.ipynb)

## Problem
A subscription (telecom) company is losing customers. The goal is to **identify customers at risk of cancelling** so the business can act before they leave, and to explain how the business should use the model.

## Data
- **Source:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers, 21 columns (7,032 after cleaning)
- **Target:** `Churn` (Yes = left, No = stayed)
- **Class balance:** about 26.5% churned, 73.5% stayed, so the data is **imbalanced**

## Approach
1. **EDA and cleaning**
   - `TotalCharges` was stored as text because 11 new customers (tenure 0) had blank values. I converted it to numbers and removed those 11 rows (under 0.2% of the data).
   - Month-to-month customers churn far more (about 42%) than one-year (about 11%) or two-year (about 3%) customers.
2. **Preprocessing**
   - Removed `customerID`, converted `Churn` to 1/0, one-hot encoded the text columns (30 features).
   - 80/20 stratified train/test split (5,625 / 1,407 customers), so both sets keep the same churn rate.
   - Scaled features for logistic regression.
3. **Models**
   - **Baseline:** logistic regression
   - **Improved:** logistic regression with `class_weight="balanced"` to handle class imbalance
   - **Comparison:** random forest (300 trees, max depth 8, balanced class weights)
4. **Threshold selection** based on business cost
5. **Explainability:** feature importance from the random forest

## Results (test set, churn class)

| Model | Precision | Recall | F1 | Churners caught (of 374) |
|---|---|---|---|---|
| Baseline LR | 0.65 | 0.57 | 0.61 | 215 |
| **Balanced LR (chosen)** | 0.49 | **0.80** | 0.61 | **298** |
| Random forest | 0.52 | 0.78 | 0.62 | 291 |

**Why accuracy isn't used:** a model that predicts "no one churns" would be 73.5% accurate but catch zero churners. Recall and precision show whether the model actually finds the customers who leave.

**Chosen model:** balanced logistic regression. It has the highest recall and is simple to explain.

## Threshold choice

| Threshold | Caught | Missed | False alarms | Precision | Recall |
|---|---|---|---|---|---|
| 0.3 | 347 | 27 | 490 | 0.41 | 0.93 |
| **0.4 (chosen)** | **326** | **48** | **395** | **0.45** | **0.87** |
| 0.5 | 298 | 76 | 309 | 0.49 | 0.80 |
| 0.6 | 268 | 106 | 225 | 0.54 | 0.72 |
| 0.7 | 230 | 144 | 148 | 0.61 | 0.61 |

**I chose 0.4.** It catches **326 of 374 churners (87%)**. Lowering it to 0.3 would catch only 21 more churners but add 95 more false alarms. Missing a churner loses all their future revenue, while a false alarm only costs a retention offer, so prioritising recall makes business sense. If retention offers were expensive, 0.5 would be a more cautious choice.

## What drives churn
Top drivers (random forest feature importance):
1. **Tenure:** newer customers are much more likely to leave
2. **Total charges**
3. **Two-year contract:** strongly linked to staying
4. Monthly charges
5. Fibre optic internet
6. Paying by electronic check

*Feature importance shows how much a feature matters, not the direction. Direction comes from the EDA.*

## How the business should use it
- **Score every customer monthly** and flag those above the 0.4 threshold as "at risk".
- **Target retention offers at flagged customers**, especially new customers on month-to-month contracts with high monthly bills. For example, offer a discount for switching to a one- or two-year contract.
- **Encourage automatic payment methods** over electronic check.
- Track whether flagged customers who received offers stay longer, to measure the model's real value.

## Limitations
- Precision is 0.45 at the chosen threshold, so more than half of flagged customers wouldn't actually have left. Offers must be cheap enough to justify this.
- The data is a single snapshot from one company, so patterns may change over time and the model should be retrained regularly.
- Feature importance doesn't prove cause. For example, fibre optic customers may churn because of price or service quality, not the technology itself.
- No hyperparameter tuning was done yet. Tuning or gradient boosting could improve results.

## How to run
1. Click the **Open in Colab** badge above.
2. Go to **Runtime → Run all**. The data loads directly from this repository, so no setup is needed.

**Tools:** Python, pandas, matplotlib, seaborn, scikit-learn, Google Colab

## Demo video
🎥 YouTube: *((https://youtu.be/NKmlKwzdMIY))*
💼 LinkedIn post: *((https://lnkd.in/p/eiiN8idD))*
