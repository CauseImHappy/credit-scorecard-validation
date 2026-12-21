# Credit Scorecard with Model Validation

Predicting which borrowers will become seriously delinquent within two years, and validating the model the way a bank's credit risk team would.

> **Status:** Complete, Dec 2026
> **Author:** Lua Xuan Zi (Lea) · [LinkedIn](https://www.linkedin.com/in/luaxuanzi) · [GitHub](https://github.com/CauseImHappy)

## Why this project

Banks lend money every day and need to know who is likely to repay. A credit scorecard turns a borrower's history into a probability of default, which drives approval decisions, credit limits, pricing and capital. This project builds that model end to end and focuses on what a bank actually checks before trusting it: discrimination, calibration, stability, explainability and fairness.

## Data

- **Source:** [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) (Kaggle, 2011), downloaded from its [OpenML copy](https://www.openml.org/d/45577) (dataset 45577) with `src/get_data.py`. The data is not stored in this repository.
- **Size:** 150,000 borrowers, 10 features
- **Target:** `SeriousDlqin2yrs`, which means 90+ days past due within 2 years (6.68% of borrowers, so the classes are imbalanced)
- **Features:** revolving credit utilisation, age, debt ratio, monthly income, number of open credit lines, past-due counts, dependants

## Approach

1. **Cleaning** (`src/data_prep.py`):
   - Dropped the one borrower under 18.
   - Past-due counts of 96 and 98 are placeholder codes, not real counts. The same 269 borrowers carry them in all three past-due columns, and over half of them default. They're kept as their own high-risk group, not dropped.
   - Utilisation above 10 (the 241 borrowers at over 10 times their limit) is treated as a data error and set to missing.
   - Missing income (19.8%) and dependants (2.6%) are kept as their own bin, not filled in.
2. **Feature engineering** (`src/woe.py`): each feature is cut into up to 10 bins. The binning merges bins smaller than 2% of borrowers and forces default rate to move in one direction only. Weight of Evidence (WoE) and Information Value (IV) are then computed on the training set only.
3. **Models:**
   - Logistic regression on WoE features, the interpretable, regulator-friendly baseline (champion). Features with IV < 0.02 are dropped, and so are features whose coefficient has the wrong sign.
   - XGBoost on the cleaned raw features, the challenger. It uses early stopping on a held-back slice of the training data and no class reweighting.
4. **Validation:** stratified 70/30 train/test split, with every result reported on the 30% test set. The dataset has no dates, so an out-of-time check isn't possible.
5. **Explainability:** coefficients and the points table for logistic regression, and SHAP values for XGBoost.
6. **Scorecard:** probabilities converted to points. 600 points = odds of 50:1 good to bad, and every 20 points doubles the odds.
7. **Cut-off:** chosen on the training set to maximise profit, assuming one default costs 5 times the profit from one good loan. The result is then checked on the test set.

## Results

Test set: 45,000 borrowers.

| Model | AUC | Gini | KS | Brier |
|---|---|---|---|---|
| Logistic regression (WoE) | 0.854 | 0.708 | 0.550 | 0.0507 |
| XGBoost | 0.868 | 0.735 | 0.581 | 0.0487 |

**Key findings:**
- Revolving utilisation and past-due history drive default. They have the highest IV (utilisation 1.10, times 90+ days late 0.85) and make up 34% and 36% of XGBoost's SHAP importance respectively.
- XGBoost gains 2.7 Gini points over logistic regression (0.735 vs 0.708). Logistic regression is easier to explain and audit, since every decision can be read off the points table.
- At a cut-off of 542 points, the bank approves 89.8% of applicants. The default rate among approved borrowers falls from 6.68% to 3.41%, and 54% of defaulters are rejected, at the cost of rejecting 7% of good borrowers. Under the cost assumption, profit per applicant rises from 0.599 to 0.715 units (+19%).
- Number of open credit lines looks risky on its own when low (IV 0.06). But its coefficient turns positive once utilisation and late payments are in the model, so it was removed: a scorecard shouldn't give points in the wrong direction.
- Above a utilisation of 1.0 (borrowers over their limit), XGBoost's predicted risk jumps sharply. See `figures/shap_utilisation.png`.

![ROC and KS](figures/roc_ks.png)

## Model risk and fairness

- **Calibration:** both models predict the overall default rate closely (LR 6.62%, XGBoost 6.63% vs 6.68% actual). In the riskiest 10% of borrowers, LR predicts 34.4% against 36.0% actual. LR over-predicts in the safest groups (1.05% predicted vs 0.49% actual in the lowest decile), which is conservative.
  ![Calibration](figures/calibration.png)
- **Stability:** PSI between train and test is 0.0001 for the scorecard and at most 0.0003 for any single feature, well below the 0.10 warning level. This is expected from a random split. In use, PSI would be tracked monthly on new applicants to catch drift.
- **Fairness:** default rates fall steeply with age, from 12.4% for ages 18–29 to 2.1% for 70+. At the 542 cut-off, 80.7% of 18–29s are approved, compared with 98.4% of those 70 and over. Removing age from the model costs only 0.7 Gini points (0.708 to 0.701). But at the same overall approval rate, the 18–29 approval rate only rises to 82.3%, because utilisation and late payments already differ by age and carry much of the same information. Age is a protected attribute in many jurisdictions. In practice, I would remove it and then check the remaining features for proxy effects, agreeing the approach with compliance.
  ![Approval rate by age band](figures/fairness_age.png)
- **Limitations:** public dataset from 2011, US borrowers rather than Malaysian, no macroeconomic variables, no application dates (so no out-of-time test), and a cut-off based on an assumed cost ratio, not real loss data. Before any real use, the model would need retraining on recent local data and monitoring with PSI.

## How to run

```bash
git clone https://github.com/CauseImHappy/credit-scorecard-validation
cd credit-scorecard-validation
pip install -r requirements.txt
python src/get_data.py
jupyter notebook notebooks/
```

Run the notebooks in order (01 → 04). Notebooks 03 and 04 use files saved by the earlier ones.

## Repository structure

```
├── data/            # raw data and saved models (not committed; run src/get_data.py)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_woe_logistic.ipynb          # binning, WoE/IV, logistic regression, points scorecard
│   ├── 03_xgboost_shap.ipynb
│   └── 04_validation_fairness.ipynb   # AUC/Gini/KS/Brier, calibration, PSI, cut-off, age fairness
├── src/
│   ├── get_data.py      # download from OpenML
│   ├── data_prep.py     # cleaning rules and train/test split
│   ├── woe.py           # monotonic binning, WoE and IV
│   └── metrics.py       # KS, calibration table, PSI
├── figures/         # plots and results tables
├── requirements.txt
└── README.md
```

## Tools

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, statsmodels, matplotlib
