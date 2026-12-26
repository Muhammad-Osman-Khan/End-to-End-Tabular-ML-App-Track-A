"""
DeliveryIQ - File 4 of 4: app.py
================================
Run from the project folder (after train.py):
  streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from pipeline import RAW_FEATURES
from predict import ARTIFACT_PATH, DEFAULT_THRESHOLD, NEW_ORDERS_PATH, score_dataframe, score_order

st.set_page_config(page_title="DeliveryIQ", layout="wide")
st.title("DeliveryIQ: QuickBite Late-Delivery Warning App")
st.caption("Loads the saved `deliveryiq_v1.joblib` pipeline and validates every order before scoring.")

if not ARTIFACT_PATH.exists():
    st.error("Model artifact not found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load_model():
    """Load the saved joblib pipeline once per Streamlit server process."""
    return joblib.load(ARTIFACT_PATH)


model = load_model()
threshold = st.slider("Warning probability cutoff", 0.10, 0.90, DEFAULT_THRESHOLD, 0.05)

single_tab, batch_tab = st.tabs(["Single order", "Batch CSV"])

with single_tab:
    col1, col2, col3, col4, col5 = st.columns(5)
    distance_km = col1.number_input("Distance (km)", min_value=0.5, max_value=30.0, value=6.5, step=0.5)
    item_count = col2.number_input("Items", min_value=1, max_value=20, value=3, step=1)
    prep_mins = col3.number_input("Est. prep (min)", min_value=2, max_value=60, value=11, step=1)
    is_rainy = col4.selectbox("Rainy?", [0, 1], index=1, format_func=lambda v: "Yes" if v else "No")
    is_peak = col5.selectbox("Peak hour?", [0, 1], index=1, format_func=lambda v: "Yes" if v else "No")

    if distance_km > 8 or item_count > 6 or prep_mins > 15:
        st.warning("These inputs are beyond the training data (8 km, 6 items, 15 min). Treat the score with caution.")

    result = score_order(
        {
            "distance_km": distance_km,
            "item_count": item_count,
            "estimated_prep_mins": prep_mins,
            "is_rainy": is_rainy,
            "is_peak_hour": is_peak,
        },
        threshold=threshold,
        model=model,
    )
    m1, m2 = st.columns(2)
    m1.metric("Predicted late probability", f"{result['prob_late']:.1%}")
    m2.metric(
        f"Decision (cutoff {threshold:.0%})",
        "WARN: High late risk" if result["warn_late"] else "No warning",
    )

with batch_tab:
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{c}`" for c in RAW_FEATURES))
    st.download_button(
        "Download sample CSV",
        NEW_ORDERS_PATH.read_bytes(),
        file_name="new_orders.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("Orders CSV", type="csv")

    if uploaded is not None:
        try:
            scored = score_dataframe(pd.read_csv(uploaded), threshold=threshold, model=model)
        except (ValueError, UnicodeDecodeError) as err:
            # pandas parse errors and empty files are subclasses of ValueError.
            st.error(f"Could not score this file. {err}")
        else:
            ok = scored["status"] == "OK"
            c1, c2, c3 = st.columns(3)
            c1.metric("Orders scored", int(ok.sum()))
            c2.metric("Late warnings", int((scored.loc[ok, "warn_late"] == True).sum()))  # noqa: E712
            c3.metric("Rows rejected", int((~ok).sum()))
            st.dataframe(scored, hide_index=True)
            st.download_button(
                "Download results",
                scored.to_csv(index=False).encode("utf-8"),
                file_name="scored_orders.csv",
                mime="text/csv",
            )

st.divider()
model_card_path = Path(__file__).resolve().parent / "MODEL_CARD.md"
with st.expander("View Model Card"):
    st.markdown(model_card_path.read_text(encoding="utf-8"))
