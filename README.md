# N1 Disease Risk Dashboard

Streamlit dashboard for the Advanced Apex Project 1 (N1, ten-year coronary heart disease risk, logistic regression on the Framingham Heart Study data).
**Classroom demonstration on a historical public dataset. Not medical advice and not for clinical use.**

## Pages
- **Risk calculator:** enter baseline values, see the predicted ten-year risk, risk tier, whether the chosen rule flags the patient, what drives the score and where the decision boundary sits.
- **Threshold explorer:** move the threshold and see flagged share, recall, precision, false alarms and the confusion counts on training out-of-fold scores or on the test set.
- **Model results:** test metrics, ROC and precision-recall curves, odds ratios, risk tiers, subgroup recall and calibration.
- **Data and method:** dataset facts, missing-value table, outcome rates and limitations.

## How it works
`artifacts/` holds everything the app needs, exported from the final notebook run:
`model.json` (coefficients, means and scales of the 11 inputs; no pickle file), out-of-fold and test scores, curves and summary tables.
The app recomputes risk with `sigmoid(intercept + sum(coef * (x - mean) / scale))`, which matches the fitted scikit-learn pipeline exactly on the test set.
The raw dataset is not included.

## Run locally (loopback only)
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py --server.address 127.0.0.1
python test_app.py        # optional headless smoke test of every page
```

## Publish a public link
1. Push this folder to a public GitHub repo (`app.py`, `artifacts/`, `requirements.txt`, `.streamlit/`, `README.md`).
2. On https://share.streamlit.io choose "New app", select the repo and `app.py`, and deploy.
Anyone with the link can use the app. It stores no user input and contains no personal data.
