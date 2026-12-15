# Targeting Tax Audits: Predicting Tax Evasion with a Linear Probability Model and KNN

Course project for Machine Learning for Public Policy (PPHA 30545) at the University of Chicago Harris School of Public Policy.

**Question:** A tax authority can raise revenue by auditing more firms or by auditing the right ones. How well can a linear probability model (LPM) and k-nearest neighbors (KNN) predict which audited firms evaded taxes, and what goes wrong if such a model is used to choose future audits?

**Data:** 776 firms that the government of India suspected of tax evasion and the Comptroller and Auditor General of India then audited (775 after dropping one missing value), with ten predictors: spending discrepancies, revenue, sector risk and several computed risk scores. The data are the course's version of the UCI [Audit Data](https://doi.org/10.24432/C5930Q) (Hooda, 2018; CC BY 4.0).

**Approach:**
1. 50/50 train/validation split
2. LPM with all predictors, classified at thresholds of 0.5 and 0.6, plus the ROC curve (AUC 0.976)
3. KNN (k = 5) with raw and with standardized predictors
4. k chosen from 1 to 50 by 5-fold cross-validation

## Results

| Model | Validation error | Share of flagged firms that evaded |
|---|---|---|
| LPM, threshold 0.5 | 9.54% | 94.2% |
| LPM, threshold 0.6 | 11.08% | 96.8% |
| KNN, k = 5 | 3.61% | 98.0% |
| KNN, k = 5, scaled | 5.67% | 95.4% |

KNN beats the LPM, and the unscaled version beats the scaled one. The reason is in the data: a firm is labeled an evader exactly when its Audit_Risk score is above 1, and Audit_Risk is one of the predictors with the widest spread, so it dominates unscaled distances. The same sharp rule explains why cross-validation picks k = 1 (CV error 2.06%).

Raising the threshold from 0.5 to 0.6 trades 4 fewer wasted audits for 10 more missed evaders. Since a missed evader costs lost revenue and weakens deterrence, I argue the two errors should not be weighted equally.

The bigger problem is the sample. Every firm in the data was audited because it was already suspected, so a model trained on it learns what past suspects look like. Used to target audits, it keeps auditing similar firms and never learns about evaders who look different, a feedback loop that worsens over time.

The full analysis is in [`Tax_Evasion_Audit_Targeting.ipynb`](Tax_Evasion_Audit_Targeting.ipynb).

## Running it

The data are in `data/Data-Audit.csv`. You'll need Python with pandas, numpy, matplotlib, statsmodels and scikit-learn.
