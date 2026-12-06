"""DataHarbor Analytics | Credit default early-warning app (Task 5)."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, precision_score, recall_score

# CreditCleaner must be importable: the saved pipeline refers to it by name.
from credit_utils import FEATURES, TARGET, CreditCleaner, standardise_columns  # noqa: F401

BASE = Path(__file__).parent
MODEL_PATH, META_PATH = BASE / "credit_default_model.joblib", BASE / "model_meta.json"

st.set_page_config(page_title="DataHarbor | Credit Default Risk", page_icon="💳", layout="wide")

# ---------- Labels from the data dictionary (codes after cleaning) ----------
SEX = {1: "Male", 2: "Female"}
EDUCATION = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
MARRIAGE = {1: "Married", 2: "Single", 3: "Other"}
PAY_LABELS = {-2: "-2 · no use", -1: "-1 · paid in full", 0: "0 · revolving (min. paid)",
              **{k: f"{k} · {k} month{'s' if k > 1 else ''} late" for k in range(1, 8)},
              8: "8 · 8+ months late"}

DEFAULTS = {"LIMIT_BAL": 150000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 35,
            **{f"PAY_{i}": 0 for i in range(1, 7)},
            **{f"BILL_AMT{i}": 20000 for i in range(1, 7)},
            **{f"PAY_AMT{i}": 2000 for i in range(1, 7)}}
LOW_RISK = {"LIMIT_BAL": 300000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 2, "AGE": 42,
            **{f"PAY_{i}": -1 for i in range(1, 7)},
            **{f"BILL_AMT{i}": 40000 for i in range(1, 7)},
            **{f"PAY_AMT{i}": 40000 for i in range(1, 7)}}
HIGH_RISK = {"LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 3, "MARRIAGE": 2, "AGE": 24,
             "PAY_1": 2, "PAY_2": 2, "PAY_3": 3, "PAY_4": 2, "PAY_5": 2, "PAY_6": 0,
             **{f"BILL_AMT{i}": 48000 for i in range(1, 7)},
             **{f"PAY_AMT{i}": 500 for i in range(1, 7)}}

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


# ---------- Cached loading ----------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_meta():
    return json.loads(META_PATH.read_text())


def apply_preset(values):
    st.session_state.update(values)


def probability(model, frame):
    return model.predict_proba(frame[FEATURES])[:, 1]


def ago(i):
    return "last month" if i == 1 else f"{i} months ago"


def risk_signals(v):
    """Plain-language red flags based on the features the model relies on most."""
    s = []
    if v["PAY_1"] >= 1:
        s.append(f"Last month's repayment was {v['PAY_1']} month(s) late. This is the strongest predictor in the model.")
    late_recent = sum(v[f"PAY_{i}"] >= 1 for i in range(2, 7))
    if late_recent >= 2:
        s.append(f"Late payments in {late_recent} of the 5 earlier months (a repeat pattern).")
    if v["BILL_AMT1"] > 0 and v["LIMIT_BAL"] > 0 and v["BILL_AMT1"] / v["LIMIT_BAL"] > 0.8:
        s.append(f"Last bill is {v['BILL_AMT1'] / v['LIMIT_BAL']:.0%} of the credit limit (high utilisation).")
    if v["BILL_AMT1"] > 0 and v["PAY_AMT1"] < 0.1 * v["BILL_AMT1"]:
        s.append("Less than 10% of last month's bill was paid.")
    return s or ["No strong red flags from these simple rules. The model still scores the full profile."]


# ---------- Tab 1: single client ----------
def render_single(model, thr):
    st.subheader("Score one client")
    st.caption("Enter the profile and the last six months of repayment history. "
               "The app returns the probability of default next month and whether to call the client first.")

    b1, b2, _ = st.columns([1.3, 1.3, 4])
    b1.button("Load low-risk example", on_click=apply_preset, args=(LOW_RISK,))
    b2.button("Load high-risk example", on_click=apply_preset, args=(HIGH_RISK,))

    vals = {}
    st.markdown("#### Profile")
    p1, p2, p3, p4, p5 = st.columns(5)
    vals["LIMIT_BAL"] = p1.number_input("Credit limit (NT$)", min_value=10000, max_value=1000000,
                                        step=10000, key="LIMIT_BAL")
    vals["SEX"] = p2.selectbox("Sex", list(SEX), format_func=SEX.get, key="SEX")
    vals["EDUCATION"] = p3.selectbox("Education", list(EDUCATION), format_func=EDUCATION.get, key="EDUCATION")
    vals["MARRIAGE"] = p4.selectbox("Marital status", list(MARRIAGE), format_func=MARRIAGE.get, key="MARRIAGE")
    vals["AGE"] = p5.number_input("Age", min_value=21, max_value=79, step=1, key="AGE")

    st.markdown("#### Repayment status (PAY)")
    st.caption("PAY_1 is the most recent month. Codes: -2 no use, -1 paid in full, 0 revolving credit, 1-8 months late.")
    for i, col in zip(range(6, 0, -1), st.columns(6)):
        vals[f"PAY_{i}"] = col.selectbox(f"PAY_{i} ({ago(i)})", list(PAY_LABELS),
                                         format_func=PAY_LABELS.get, key=f"PAY_{i}")

    with st.expander("Bill statements and payments (NT$)"):
        bill_cols, paid_cols = st.columns(6), st.columns(6)
        for i in range(1, 7):
            vals[f"BILL_AMT{i}"] = bill_cols[i - 1].number_input(
                f"Bill {ago(i)}", min_value=-1000000, max_value=1000000, step=1000, key=f"BILL_AMT{i}")
            vals[f"PAY_AMT{i}"] = paid_cols[i - 1].number_input(
                f"Paid {ago(i)}", min_value=0, max_value=1000000, step=1000, key=f"PAY_AMT{i}")

    st.divider()
    prob = float(probability(model, pd.DataFrame([vals]))[0])
    flagged = prob >= thr

    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Probability of default next month", f"{prob:.1%}")
        if flagged:
            st.error(f"**CALL FIRST.** Probability is at or above the {thr:.3f} operating threshold.")
        else:
            st.success(f"**Standard follow-up.** Probability is below the {thr:.3f} operating threshold.")
    with r2:
        st.markdown("**Why? Simple risk signals**")
        for s in risk_signals(vals):
            st.write(f"- {s}")

    fig, ax = plt.subplots(figsize=(8, 1.3))
    ax.barh([0], [1], color="#eeeeee", height=0.5)
    ax.barh([0], [prob], color="#c0392b" if flagged else "#2c7fb8", height=0.5)
    ax.axvline(thr, color="k", ls="--")
    ax.text(thr, 0.42, f"threshold {thr:.3f}", ha="center", fontsize=9)
    ax.set(xlim=(0, 1), yticks=[], xlabel="Predicted probability of default")
    ax.grid(False)
    st.pyplot(fig)
    plt.close(fig)


# ---------- Tab 2: batch call list ----------
def render_batch(model, thr):
    st.subheader("Batch scoring: daily call list")
    st.write("Upload one row per client. The 23 model features are required; `ID` is optional. "
             "If the file also has the actual outcome column `default`, the app reports how the threshold performed.")

    template = pd.DataFrame([{"ID": 1, **DEFAULTS}])[["ID", *FEATURES]]
    st.download_button("Download CSV template", template.to_csv(index=False), "client_template.csv", "text/csv")

    up = st.file_uploader("Client file (CSV)", type="csv")
    if up is None:
        st.info("Upload a CSV to build the call list.")
        return

    raw = pd.read_csv(up)
    ids = raw["ID"] if "ID" in raw.columns else pd.Series(np.arange(1, len(raw) + 1))
    raw = standardise_columns(raw)

    missing = [c for c in FEATURES if c not in raw.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
        return
    X = raw[FEATURES].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        st.error("Some feature values are missing or non-numeric. Please fix the file and re-upload.")
        return

    proba = probability(model, X)
    flagged = proba >= thr
    out = pd.DataFrame({"ID": ids.to_numpy(), "default_probability": np.round(proba, 4), "call_first": flagged})

    if TARGET in raw.columns:
        y = raw[TARGET].to_numpy()
        c = st.columns(4)
        c[0].metric("Clients flagged", f"{flagged.sum():,} ({flagged.mean():.0%})")
        c[1].metric("Recall on defaulters", f"{recall_score(y, flagged):.1%}")
        c[2].metric("Precision", f"{precision_score(y, flagged, zero_division=0):.1%}")
        c[3].metric("Defaulters caught", f"{(flagged & (y == 1)).sum():,} of {(y == 1).sum():,}")
    else:
        st.metric("Clients flagged for a call", f"{flagged.sum():,} of {len(flagged):,}")

    out = out.sort_values("default_probability", ascending=False).reset_index(drop=True)
    out.index = out.index + 1
    out.index.name = "priority"
    st.dataframe(out, column_config={
        "default_probability": st.column_config.ProgressColumn(
            "Default probability", min_value=0.0, max_value=1.0, format="%.2f")})
    st.download_button("Download scored call list", out.to_csv(), "call_list.csv", "text/csv")


# ---------- Tab 3: insights & fairness (results from the notebook) ----------
def render_insights(meta):
    st.subheader("Problem framing and success metric")
    st.markdown(
        "- **Questions:** Which borrowers are likely to default next month so officers can call them first? "
        "Which repayment behaviours drive that risk?\n"
        "- **Target:** `default` = 1 if the client defaults on next month's payment "
        f"(base rate {meta['default_rate']:.1%} over {meta['clients_after_cleaning']:,} clients).\n"
        "- **Success metric:** recall on defaulters at the point where precision ≥ 40%. "
        "A missed defaulter loses principal; a false alarm costs one courtesy call.")

    st.subheader("Model selection (validation set)")
    comp = pd.DataFrame({
        "Model": ["Logistic Regression (baseline)", "Random Forest (tuned) ✅", "XGBoost (tuned)"],
        "CV recall@P≥40% (train)": [0.631, 0.724, 0.729],
        "Val recall@P≥40%": [0.613, 0.726, 0.722],
        "Val ROC-AUC": [0.717, 0.782, 0.783],
        "Val PR-AUC": [0.506, 0.563, 0.553],
        "Recall @0.5": [0.231, 0.350, 0.347],
        "Precision @0.5": [0.718, 0.683, 0.668],
    }).set_index("Model")
    st.dataframe(comp)
    st.caption("Random Forest won on the Task 1 metric. Logistic regression underfits the non-linear repayment patterns.")

    st.subheader("Final test-set result (touched once)")
    t = meta["test"]
    cols = st.columns(3)
    cards = [("Recall @ precision ≥ 40%", t["recall_at_precision_40"]), ("ROC-AUC", t["roc_auc"]),
             ("PR-AUC", t["pr_auc"]), ("Recall at threshold", t["recall"]),
             ("Precision at threshold", t["precision"]), ("F1", t["f1"])]
    for i, (label, value) in enumerate(cards):
        cols[i % 3].metric(label, f"{value:.3f}")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ConfusionMatrixDisplay(np.array(t["confusion_matrix"]), display_labels=["Pays", "Default"]).plot(
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"Test set, threshold {meta['threshold']:.3f}", fontsize=10)
        ax.grid(False)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Threshold choice (validation)**")
        st.dataframe(pd.DataFrame({
            "Threshold": [0.5, 0.5, meta["threshold"]],
            "Precision": [0.683, 0.478, 0.400],
            "Recall": [0.350, 0.614, 0.726],
            "F1": [0.463, 0.537, 0.516],
            "Flagged %": [0.113, 0.284, 0.402]},
            index=["No handling", "Class weights", "Threshold tuning (chosen)"]))
        st.caption("Threshold tuning keeps the probabilities and moves only the cut-off, "
                   "so it is the only option here that meets the 40% precision floor while recovering the most defaulters.")

    st.subheader("What drives the risk?")
    top = pd.Series({"PAY_1": 0.0770, "PAY_2": 0.0174, "LIMIT_BAL": 0.0098, "PAY_3": 0.0081, "PAY_4": 0.0051})
    fig, ax = plt.subplots(figsize=(6, 2.6))
    top[::-1].plot.barh(ax=ax, color="#c0392b")
    ax.set(xlabel="Drop in validation ROC-AUC when shuffled", title="Permutation importance (top 5)")
    st.pyplot(fig)
    plt.close(fig)
    st.markdown(
        "- **PAY_1 (last month's status)** is by far the strongest signal. In the training data, the default rate is "
        "about 13-16% for clients who paid on time, about 35% at one month late, and about 50-80% at two or more months late.\n"
        "- **Credit limit (LIMIT_BAL)** matters too: lower limits show higher default rates.")

    st.subheader("Generalisation")
    st.write("An unconstrained decision tree reaches 100% training recall@P≥40% but 0% cross-validated recall, "
             "a textbook high-variance failure. The tuned Random Forest scores 0.790 on training and 0.728 "
             "in cross-validation, with the gap narrowing as data grows.")

    st.subheader("Fairness audit (test set, global threshold)")
    fair = pd.DataFrame({
        "Group": ["Female", "Male", "Age 30-39", "Age 40+", "Age <30"],
        "Recall (TPR)": [0.720, 0.689, 0.683, 0.712, 0.727],
        "False-negative rate": [0.280, 0.311, 0.317, 0.288, 0.273],
        "Precision": [0.372, 0.397, 0.375, 0.411, 0.362],
        "Selection rate": [0.401, 0.423, 0.379, 0.418, 0.436],
        "Clients": [3661, 2332, 2208, 1858, 1927]}).set_index("Group")
    st.dataframe(fair)
    st.write("The male-female recall gap is -0.031 (95% bootstrap CI -0.078 to +0.019), so the data does not show a "
             "statistically clear difference. Women's precision is lower, though (0.372 vs 0.397).")

    mit = pd.DataFrame({
        "Strategy": ["No mitigation (global threshold)", "A: Fairlearn ThresholdOptimizer (TPR parity)"],
        "Recall female": [0.720, 0.635], "Recall male": [0.689, 0.573],
        "Recall gap (M-F)": [-0.031, -0.062], "Overall recall": [0.707, 0.609], "Overall precision": [0.382, 0.467]
    }).set_index("Strategy")
    st.markdown("**Mitigation test:** Fairlearn's ThresholdOptimizer widened the recall gap and reduced overall recall, "
                "so it did not improve the outcome in this test.")
    st.dataframe(mit)

    st.subheader("Responsible use")
    st.markdown(
        "- Use scores to **prioritise outreach** (reminders and courtesy calls), not to automatically decline or penalise clients.\n"
        "- The training data is a historical UCI dataset. Re-validate on current customers before live use.\n"
        "- Recheck the threshold and the group audit whenever the population or the economy shifts.")


# ---------- Layout ----------
def main():
    if not (MODEL_PATH.exists() and META_PATH.exists()):
        st.error("Model files not found. Run `python save_model.py` first.")
        return

    model, meta = load_model(), load_meta()
    thr = meta["threshold"]

    with st.sidebar:
        st.header("💳 DataHarbor Analytics")
        st.markdown(f"**Model:** {meta['model_name']}")
        st.metric("Operating threshold", f"{thr:.3f}",
                  help="Lowest threshold at which validation precision stays at or above 40%.")
        st.metric("Test recall on defaulters", f"{meta['test']['recall']:.1%}")
        st.metric("Test precision", f"{meta['test']['precision']:.1%}")
        st.caption("Trained on 60% of the clients, with hyper-parameters tuned by 5-fold CV. "
                   "Scores are probabilities. Use them to prioritise calls, not to decide credit automatically.")

    st.title("Credit default early-warning tool")
    tab1, tab2, tab3 = st.tabs(["🧾 Score one client", "📋 Batch call list", "📊 Insights & fairness"])
    with tab1:
        render_single(model, thr)
    with tab2:
        render_batch(model, thr)
    with tab3:
        render_insights(meta)


main()