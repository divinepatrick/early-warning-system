import json, sys
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).parent / "src"))
from config import MODEL_DIR, REPORT_DIR, STAGED, tier

st.set_page_config(page_title="Student Early-Warning System", layout="wide")
st.title("Student Early-Warning System")

stage = st.sidebar.selectbox("Checkpoint", list(STAGES),
format_func=lambda s: STAGES[s]["name"])
threshold = st.sidebar.slider("Alert threshold", 0.1, 0.9, 0.4, 0.05)

model_file = MODEL_DIR / f"stage{stage}.joblib"
if not model_file.exists():
    st.error("Model not found. Run: python src/train.py")
    st.stop()
bundle = joblib.load(model_file)
model, columns = bundle["model"], bundle["columns"]

tab1, tab2, tab3 = st.tabs(["Predict", "Model performance", "Risk factors"])
with tab1:
    up = st.file_uploader("Student CSV", type="csv")
    use_sample = st.button("Use sample data (student-mat.csv)")
    df = None
    if up is not None:
        df = pd.read_csv(up, sep=None, engine="python")
    elif use_sample:
        df = pd.read_csv(Path(__file__).parent / "data" / "student-mat.csv", sep=";")

    if df is not None:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            st.error(f"Missiong columns for this checkpoint: {missing}")
        else:
            out = df.copy()
            out["risk_score"] = model.predict_proba(df[columns])[:, 1].round(3)
            out["risk_level"] = out["risk_score"].apply(tier)
            out["alert"] = out["risk_score"] >= threshold
            c1, c2, c3 = st.columns(3)
            c1.metric("Students", len(out))
            c2.metric("Alerts raised", int(out["alert"].sum()))
            c3.metric("High risk", int((out["risk_level"] == "High").sum()))
            show = ["risk_score", "risk_level", "alert"] + columns[:6]
            st.dataframe(out[show].sort_values("risk_score", ascending=False))
            st.download_button("Download results (CSV)",
            out.to_csv(index=False), "risk_report.csv")

with tab2:
    mfile = REPORT_DIR / "metrics.json"
    if mfile.exists():
        m = json.loads(mfile.read_text())[str(stage)]
        cols = st.columns(4)
        cols[0].metric("Accuracy", f"{m['accuracy']:.2f}")
        cols[1].metric("Recall (at-risk)", f"{m['precision_at_risk']:.2f}")
        cols[3].metric("ROC-AUC", f"{m['roc_auc']:.2f}")
        a, b = st.columns(2)
        for img, col in ((f"confusion_stage{stage}.png", a), (f"roc_stage{stage}.png", b)):
            if (REPORT_DIR / img).exists():
                col.image(str(REPORT_DIR / img))

with tab3:
    ofile = REPORT_DIR / f"odds_ratios_stage{stage}.csv"
    if ofile.exists():
        odds = pd.read_csv(ofile)
        st.write("Odds ratio > 1 raises the chance of being at-risk; < 1 lowers it.")
        st.dataframe(odds.head(10).round(3))
        st.dataframe(odds.tail(10).round(3))