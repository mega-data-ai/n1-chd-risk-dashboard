"""N1 Disease Risk Prediction dashboard (Advanced Apex Project 1, classroom demonstration).

Everything the app needs is in ./artifacts, exported from the final notebook run:
a plain JSON of the logistic-regression coefficients (no pickle), out-of-fold and test scores, and summary tables.
Run locally:  streamlit run app.py --server.address 127.0.0.1
"""
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ART = Path(__file__).parent / "artifacts"
BLUE, RED, GREY = "#4C78A8", "#E45756", "#7F7F7F"
st.set_page_config(page_title="N1 CHD risk dashboard", page_icon=None, layout="wide")


@st.cache_data
def load():
    model = json.loads((ART / "model.json").read_text())
    tabs = json.loads((ART / "tables.json").read_text())
    tables = {k: pd.read_json(io.StringIO(v), orient="split") for k, v in tabs["tables"].items()}
    curves = json.loads((ART / "curves.json").read_text())
    return model, tables, tabs["scalars"], curves, pd.read_csv(ART / "train_oof.csv"), pd.read_csv(ART / "test_scores.csv")


M, TB, SC, CV, TRAIN, TEST = load()
FEATS = M["features"]
THR, T_LO = M["thr"], M["t_lo"]


def risk(values):
    """Probability from the exported coefficients: sigmoid(intercept + sum(coef * (x - mean) / scale))."""
    x = np.array([values[f] for f in FEATS], float)
    z = M["intercept"] + float(np.dot(M["coef"], (x - np.array(M["mean"])) / np.array(M["scale"])))
    return 1 / (1 + np.exp(-z))


def tier(p, thr=THR):
    return "Priority invite" if p >= thr else ("Monitor" if p >= T_LO else "Routine care")


def metrics(y, p, t):
    y, f = np.asarray(y), np.asarray(p) >= t
    tp, fp = int((f & (y == 1)).sum()), int((f & (y == 0)).sum())
    fn, tn = int((~f & (y == 1)).sum()), int((~f & (y == 0)).sum())
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, flagged=100 * f.mean(), recall=tp / max(tp + fn, 1),
                precision=tp / max(tp + fp, 1), accuracy=(tp + tn) / len(y))


st.sidebar.title("N1 Disease Risk")
st.sidebar.markdown("**Apex Project**  \nStudent Name: Meghana Bharadwaj  \nStudent ID: 2025EM1300304")
st.sidebar.caption("Ten-year coronary heart disease (CHD) risk from baseline Framingham measurements. Logistic regression, 11 inputs.")
page = st.sidebar.radio("Page", ["Risk calculator", "Threshold explorer", "Model results", "Data and method"])
st.sidebar.warning("Classroom demonstration on a historical public dataset. Not medical advice and not for clinical use.")

# ------------------------------------------------------------------------------------------------ risk calculator
if page == "Risk calculator":
    st.title("Risk calculator")
    st.write(f"Enter baseline values to see the model's ten-year CHD risk and whether the chosen rule would flag the patient "
             f"(threshold **{THR:.3f}**, the highest threshold whose training out-of-fold recall is at least {M['recall_floor']:.2f}). "
             "Inputs are limited to the range seen in the training data.")
    R, T = M["ranges"], M["typical"]
    c1, c2, c3 = st.columns(3)
    v = {}
    with c1:
        v["age"] = st.slider("Age (years)", int(R["age"][0]), int(R["age"][1]), int(T["age"]))
        v["male"] = 1.0 if st.radio("Sex", ["Female", "Male"], horizontal=True) == "Male" else 0.0
        v["cigsPerDay"] = st.slider("Cigarettes per day", 0, int(R["cigsPerDay"][1]), 0)
        v["BMI"] = st.slider("BMI (kg/m2)", float(R["BMI"][0]), float(R["BMI"][1]), round(T["BMI"], 1))
    with c2:
        v["sysBP"] = st.slider("Systolic blood pressure (mmHg)", float(R["sysBP"][0]), float(R["sysBP"][1]), round(T["sysBP"], 1))
        v["totChol"] = st.slider("Total cholesterol (mg/dL)", int(R["totChol"][0]), int(R["totChol"][1]), int(T["totChol"]))
        v["glucose"] = st.slider("Glucose (mg/dL)", int(R["glucose"][0]), int(R["glucose"][1]), int(T["glucose"]))
    with c3:
        v["BPMeds"] = float(st.checkbox("Takes blood-pressure medication"))
        v["prevalentHyp"] = float(st.checkbox("Prevalent hypertension"))
        v["diabetes"] = float(st.checkbox("Diabetes"))
        v["prevalentStroke"] = float(st.checkbox("Prior stroke"))
    p = risk(v)
    flag = p >= THR
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Predicted ten-year risk", f"{100 * p:.1f}%")
    k2.metric("Average in training data", f"{100 * M['prevalence']:.1f}%")
    k3.metric("Tier", tier(p))
    k4.metric("Flagged by the rule?", "Yes" if flag else "No")
    st.caption("Tiers: Routine care below the 10:1 cost threshold "
               f"({T_LO:.3f}), Monitor up to the chosen threshold ({THR:.3f}), Priority invite from there. "
               "Predicted probabilities are somewhat too extreme (calibration slope 0.78), so read them as a ranking, not an exact risk.")

    left, right = st.columns(2)
    with left:
        st.subheader("What drives this score")
        ref = {f: (T[f] if f in T else 0.0) for f in FEATS}
        parts = {f: M["coef"][i] * (v[f] - ref[f]) / M["scale"][i] for i, f in enumerate(FEATS)}
        s = pd.Series(parts).sort_values()
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        ax.barh(s.index, s.values, color=[RED if x > 0 else BLUE for x in s.values])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("Contribution to log-odds vs a typical woman with no conditions")
        ax.set_ylabel("Input")
        st.pyplot(fig, clear_figure=True)
        st.caption("Red raises the score, blue lowers it. Associations in this dataset, not causes.")
    with right:
        st.subheader("Where the decision boundary sits")
        grid = np.linspace(R["sysBP"][0], R["sysBP"][1], 200)
        curve = [risk({**v, "sysBP": g}) for g in grid]
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        ax.plot(grid, curve, color=BLUE, label="Predicted risk, other inputs fixed")
        ax.axhline(THR, color=RED, ls="--", label=f"Chosen threshold {THR:.3f}")
        ax.axhline(0.5, color=GREY, ls=":", label="Default threshold 0.5")
        ax.plot([v["sysBP"]], [p], "o", color="k", label="This patient")
        ax.set_xlabel("Systolic blood pressure (mmHg)")
        ax.set_ylabel("Predicted ten-year risk")
        ax.legend(fontsize=7)
        st.pyplot(fig, clear_figure=True)
        hit = next((g for g, c in zip(grid, curve) if c >= THR), None)
        st.caption(f"With the other inputs as entered, the rule flags systolic pressure from about {hit:.0f} mmHg." if hit
                   else "With the other inputs as entered, no pressure in the training range reaches the threshold.")

# ------------------------------------------------------------------------------------------------ threshold explorer
elif page == "Threshold explorer":
    st.title("Threshold explorer")
    st.write("The threshold is a policy choice. A missed case loses the chance of prevention while a false alarm costs one extra assessment, "
             f"so the rule favours recall: **the highest threshold whose training out-of-fold recall is at least {M['recall_floor']:.2f}** ({THR:.3f}).")
    if "thr" not in st.session_state:
        st.session_state["thr"] = float(THR)
    b = st.columns(4)
    presets = [("Chosen rule (recall floor 0.70)", THR), ("Recall floor 0.75", float(TB["thr"].set_index("rule").loc["recall floor 0.75", "threshold"])),
               ("Cost-minimising 5:1", float(TB["thr"].set_index("rule").loc["cost 5:1", "threshold"])), ("Default 0.5", 0.5)]
    for col, (name, val) in zip(b, presets):
        col.button(name, on_click=lambda x=val: st.session_state.update(thr=x), use_container_width=True)
    t = st.slider("Probability threshold", 0.02, 0.60, step=0.002, key="thr")
    data = st.radio("Scores to evaluate", ["Training out-of-fold (used to choose the rule)", "Test set (final check, exploration only)"], horizontal=True)
    d = TRAIN if data.startswith("Training") else TEST
    m = metrics(d["y"], d["p"], t)
    k = st.columns(5)
    k[0].metric("Patients flagged", f"{m['flagged']:.1f}%")
    k[1].metric("Recall (cases caught)", f"{m['recall']:.3f}")
    k[2].metric("Precision", f"{m['precision']:.3f}")
    k[3].metric("False alarms per case found", f"{m['FP'] / max(m['TP'], 1):.1f}")
    k[4].metric("Implied cost ratio", f"{1 / t - 1:.1f} : 1")
    st.dataframe(pd.DataFrame({"Flagged": [m["TP"], m["FP"]], "Not flagged": [m["FN"], m["TN"]]}, index=["Had CHD", "No CHD"]))
    ths = np.linspace(0.02, 0.60, 291)
    rc = [metrics(d["y"], d["p"], x)["recall"] for x in ths]
    pr = [metrics(d["y"], d["p"], x)["precision"] for x in ths]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(ths, rc, color=BLUE, label="Recall")
    ax.plot(ths, pr, color=RED, label="Precision")
    ax.axhline(M["recall_floor"], color=GREY, ls=":", label="Recall floor 0.70")
    ax.axvline(t, color="k", ls="--", label=f"Selected {t:.3f}")
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("Probability threshold")
    ax.set_ylabel("Recall / precision")
    ax.legend(fontsize=8)
    st.pyplot(fig, clear_figure=True)
    st.caption("Raising the recall floor from 0.70 to 0.75 flags 46% of training patients and costs 6.7 false alarms per extra case caught, "
               "against 2.8 on average at 0.70, which is why 0.70 is the knee. The test set must not be used to pick the threshold.")

# ------------------------------------------------------------------------------------------------ model results
elif page == "Model results":
    st.title("Model results")
    t1, t2, t3, t4 = st.tabs(["Test performance", "Coefficients", "Segments and fairness", "Calibration"])
    with t1:
        tt = TB["test"].set_index("model / rule")
        st.dataframe(tt[["accuracy", "precision", "recall", "f1", "roc_auc", "avg_prec", "TP", "FP", "FN", "TN", "flagged_%"]].round(3))
        st.caption(f"{SC['n_test']} held-out patients ({SC['pos_test']} cases), scored once. ROC AUC 0.702 (95% CI 0.654 to 0.747). "
                   "The 0.70 recall floor was met out-of-fold but test recall is lower, so it is a design target, not a guarantee.")
        c1, c2 = st.columns(2)
        fig, ax = plt.subplots(figsize=(4.4, 3.6))
        ax.plot(*CV["test"]["roc"], color=BLUE)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate (recall)")
        c1.pyplot(fig, clear_figure=True)
        fig, ax = plt.subplots(figsize=(4.4, 3.6))
        ax.plot(*CV["test"]["pr"], color=BLUE)
        ax.axhline(SC["pos_test"] / SC["n_test"], color="k", ls="--", lw=0.8)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        c2.pyplot(fig, clear_figure=True)
    with t2:
        co = TB["coef"].set_index("index").sort_values("odds_ratio")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.errorbar(co["odds_ratio"], co.index, xerr=[co["odds_ratio"] - co["OR_95%_lo"], co["OR_95%_hi"] - co["odds_ratio"]], fmt="o", color=BLUE, capsize=3)
        ax.axvline(1, color="k", lw=0.8)
        ax.set_xlabel("Odds ratio (per standard deviation for numeric inputs; 0/1 step for flags), 95% bootstrap interval")
        ax.set_ylabel("Input")
        st.pyplot(fig, clear_figure=True)
        st.caption("prevalentStroke rests on 11 training events and BMI flips sign in about half of bootstrap refits, so read both with suspicion.")
    with t3:
        st.subheader("Risk tiers on the test set")
        st.dataframe(TB["tier"].set_index("segment").round(1))
        rows = []
        for col, label in [("sex", "Sex"), ("age_band", "Age band"), ("bp_status", "Blood pressure")]:
            for g, s in TEST.groupby(col):
                m = metrics(s["y"], s["p"], THR)
                rows.append({"Group": f"{label}: {g}", "Patients": len(s), "Cases": int(s["y"].sum()), "Recall": round(m["recall"], 3), "Flagged %": round(m["flagged"], 1)})
        st.subheader(f"Recall and flag rate at the chosen threshold ({THR:.3f})")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Women and younger patients are flagged less although ranking quality is the same by sex (AUC 0.682 vs 0.683): "
                   "the gap comes from the threshold on a score driven by age, pressure and sex, not from worse ranking. Small groups give unreliable estimates.")
    with t4:
        cal = TB["cal"]
        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        ax.plot(cal["predicted"], cal["observed"], "o-", color=BLUE, label="Test deciles")
        ax.plot([0, 0.5], [0, 0.5], "k--", lw=0.8, label="Perfect calibration")
        ax.set_xlabel("Mean predicted risk")
        ax.set_ylabel("Observed CHD rate")
        ax.legend()
        st.pyplot(fig, clear_figure=True)
        st.caption("Mean predicted risk matches the observed rate, but the calibration slope is 0.78, so predictions are somewhat too extreme.")

# ------------------------------------------------------------------------------------------------ data and method
else:
    st.title("Data and method")
    st.write(f"**Data.** Framingham Heart Study CHD data on Kaggle (aasheesh200, derived from the NHLBI study), accessed {SC['access']}. "
             f"4,240 patients, 16 columns, 644 cases (15.2%). One row is one patient at the baseline exam; `TenYearCHD` is 1 if CHD developed within ten years. "
             "There is no identifier or date, so the label is binary and not time-to-event.")
    st.write(f"**Method.** Stratified 80/20 split (seed 42): {SC['n_train']} training and {SC['n_test']} test patients. Imputation, scaling and the model sit in one pipeline fitted on training rows. "
             "Seven engineered candidates were tested and none improved cross-validated ranking; four inputs (education, currentSmoker, diaBP, heartRate) were dropped by a written rule. "
             f"The threshold {THR:.3f} is the highest whose training out-of-fold recall is at least {M['recall_floor']:.2f}.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Missing values (training rows)")
        st.dataframe(TB["miss"].round(3), hide_index=True)
    with c2:
        st.subheader("CHD rate by yes/no feature (recorded values)")
        st.dataframe(TB["cat"].drop(columns=["index"]), hide_index=True)
    st.subheader("Limitations")
    st.markdown("- Modest discrimination (ROC AUC 0.70); about 38% of test cases are missed at the chosen threshold.\n"
                "- Historical, mostly white cohort; units and education codes are unverified; no censoring or time variable.\n"
                "- The 0.70 recall floor and a flagged share near 40% are policy assumptions for the programme to confirm.\n"
                "- The score uses sex and age and flags fewer women and younger patients. Use it only to order an invitation list that clinicians review.")
