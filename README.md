# KodiScore: Early-Warning Rent Credit Score (Synthetic Data)

A machine-learning pipeline that predicts whether a tenant will default on rent, using only their **first six months** of payment history, and turns the prediction into a 300–850 "RentScore" with risk bands. A FastAPI service and a Streamlit page let you try it.

> **Important:** all data is synthetic. The results show that the pipeline works and how I tested it. They **DO NOT** show that rent history alone can predict default for real tenants.

![KodiScore demo](docs/demo.png)

## Why this project
I chose this project because I believe rent payment history can tell us more about someone's financial reliability, especially for people who don't have a formal credit history. I wanted to explore how that information could be used to assess creditworthiness. More importantly, I wanted to build the entire process myself, from working with the data to developing the model, while also being honest about its limitations and making sure I wasn't getting misleading results through data leakage or an overly optimistic model.

## Data
- 500 synthetic tenants, 3–36 months of history each. Per month: payment status (none / partial / full), days late, amount, payment method. The data was generated with a Python script written with AI assistance.
- Tenant behaviours: always on time, consistently 5–10 days late, 1–2 gaps (e.g. travel or job loss), chronic late payers, new tenants, and tenants who stop paying.
- Label `defaulted`: ≥3 unpaid months in the last 6, **or** total arrears > 2× monthly rent. 8 labels were flipped each way as random noise (v2 flipped 9 each way).
- **v2** let early lateness identify every defaulter, so it was too easy. **v3** adds tenants who pay on time for 6+ months and then collapse, plus chronically late tenants who never default.

## Method
1. **Prediction window.** Features come from months 1–6 only. Tenants need 12+ months of history so the feature window never overlaps the label window (359 eligible tenants, 65 defaulters, 18.1%).
2. **Features.** Counts of partial and unpaid months, shortfall in months of rent, count of payments more than 3 days late, average days late, 3-month vs 3-month trends, payment-method counts and primary method, rent.
3. **Evaluation.** Stratified 5-fold CV repeated 5 times, scored with PR-AUC (random-guess baseline = default rate, ≈0.18). Final check on a 20% holdout (72 tenants, 13 defaulters).
4. **Explainability.** SHAP (TreeExplainer) on the random forest.

## What I found

### Leakage check
Using whole-tenure features, the correlation with `defaulted` was 0.75 (missed-payment count). With the M1–M6 window and no overlap it fell to −0.03. The first number was mostly the label rule talking.

### Model comparison (repeated CV, PR-AUC, baseline 0.181)
| Model | Features | PR-AUC |
|---|---|---|
| Logistic regression | all 13 | 0.273 ± 0.060 |
| Random forest | all 13 | 0.383 ± 0.083 |
| Gradient boosting | all 13 | 0.375 ± 0.094 |

Algorithm choice made little difference. The features were the limit. Lateness behaves like a threshold, so the linear model trails.

### Mistakes I caught
- **v2 score of 0.81 was too good.** The generator made every defaulter show early lateness. v3 fixes this, and the forest dropped to about 0.38.
- **Hand-picked top-3 features scored 0.48, but that was optimistic.** I chose them after seeing the full data. Selecting 3 features automatically *inside* each CV fold gave 0.258.
- **Built-in forest importance ranked rent #2.** Permutation importance on held-out data and CV both showed rent adds nothing.
- **A stale notebook variable** once made me read v2 results as v3. I now print shapes before every modelling step.
- **A tenant who paid nothing got a "low risk" score.** Found while testing the demo. The lateness features only look at months that were paid, so six unpaid months looked like perfect punctuality. The training data also never had more than one unpaid month in months 1–6, so the model could not judge such a case. The API now refuses to score histories with two or more unpaid months and flags them for manual review.

### Feature sets (CV on the development set only)
| Features | PR-AUC |
|---|---|
| All 13 | 0.371 ± 0.102 |
| No rent | 0.380 ± 0.100 |
| Behaviour only (7) | 0.403 ± 0.107 |

The differences are well inside the noise. I kept the behaviour-only set because rent and payment method have no sensible link to ability to pay, not because of the 0.03 gain.

### Holdout (72 tenants, 13 defaulters)
| Model | PR-AUC |
|---|---|
| Random forest, all features (pre-declared) | 0.384 (95% bootstrap interval 0.19–0.62) |
| Random forest, behaviour only | 0.567 (exploratory) |

The second score used the holdout a second time after a feature choice informed by an analysis that included those tenants, and 13 defaulters is a small sample. The CV estimate (about 0.40) is the realistic expectation.

### RentScore bands (out-of-fold, development set)
| Band | Tenants | Default rate |
|---|---|---|
| E (riskiest) | 58 | 38% |
| D | 57 | 18% |
| C | 57 | 18% |
| B | 57 | 7% |
| A (safest) | 58 | 10% |

The score separates high-risk from low-risk tenants, but not the middle. Differences between neighbouring bands, such as B vs A, are within sampling noise at about 57 tenants per band.

### SHAP
`average_days_late_6m` dominates. Several patterns are **counter-intuitive** (more late months and early missed payments lower the predicted risk). They come from how the synthetic data was built (chronically late tenants who recover, and gap tenants who bounce back). They show what the model learned from this data, not how real tenants behave.

## Demo and architecture
```
Streamlit page  --->  FastAPI  POST /score  --->  feature code + model + band cutoffs
(streamlit_app.py)    (app/main.py)               (app/features.py, model.joblib, band_cuts.json)
```
- **Shared feature code.** `app/features.py` is used by the notebook and the API, and I checked that it reproduces the notebook's features exactly for all 359 tenants.
- **Input validation.** The API expects six months of status (0/1/2), amounts and days late, plus monthly rent, and rejects anything else with a clear error.
- **Startup checks.** The server refuses to start if the saved model and the feature list disagree.
- **Out-of-range guard.** Histories with two or more unpaid months return "Out of range" instead of a score (see Mistakes I caught).
- **Explanations.** The response includes the three features that moved the score most (SHAP), and the page shows what the band means with the observed default rates from the table above.

## Limitations
- Synthetic data; real tenants and real arrears would behave differently.
- Small sample: 65 defaulters overall, 13 in the holdout. Confidence intervals are wide.
- Scores are not calibrated probabilities. Quote the observed band default rates, not the raw model output.
- The holdout was used twice (see above).
- The model has seen at most one unpaid month in months 1–6, so it cannot score heavy early non-payers (hence the out-of-range guard).
- Band cutoffs come from out-of-fold probabilities, but the deployed model was trained on the full development set, so cutoffs are approximate.

## Next steps
- Generate a v4 dataset in which some defaulters miss payments early, and count unpaid months as late in the lateness features.
- Parse M-Pesa statements into features such as Fuliza dependence and income regularity.
- Validate on real, anonymised data if a source can be found.
- Deploy a public demo.

## Repo layout
```
data/                  synthetic CSVs (v2 = too easy, v3 = used for results)
Notebook/              kodiscore_v2.ipynb (first attempt)
kodiscore_v3.ipynb     final analysis
app/features.py        shared feature code
app/main.py            FastAPI service
streamlit_app.py       demo page
model.joblib           trained model
band_cuts.json         score band cutoffs
docs/demo.png          screenshot
README.md
```

## How to run
```
pip install -r requirements.txt
python -m uvicorn app.main:app --reload       # terminal 1: API at http://127.0.0.1:8000/docs
python -m streamlit run streamlit_app.py      # terminal 2: demo page
```
To reproduce the analysis, open `kodiscore_v3.ipynb` and use Restart → Run All