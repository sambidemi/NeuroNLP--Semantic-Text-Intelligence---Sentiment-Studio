import streamlit as st
import joblib
import pandas as pd
import numpy as np
import io

st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬", layout="wide")


@st.cache_resource
def load_model():
    """Load the sentiment pipeline once and cache it across reruns."""
    return joblib.load("sentiment_pipeline.joblib")


def normalize_label(prediction):
    """Map numeric or textual model labels to Positive/Negative."""
    label = str(prediction).strip().lower()
    if label in ("1", "positive", "pos", "good", "true"):
        return "Positive"
    if label in ("0", "negative", "neg", "bad", "false"):
        return "Negative"
    return str(prediction)


def get_prediction(pipeline, text):
    """Return (label, confidence) for a single text."""
    pred = pipeline.predict([text])[0]
    confidence = float("nan")
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba([text])[0]
        classes = list(pipeline.classes_)
        confidence = float(proba[classes.index(pred)])
    return normalize_label(pred), confidence


def is_valid_text(text):
    return text is not None and len(str(text).strip().split()) >= 3


def main():
    st.title("💬 Sentiment Analyzer")
    st.caption("Powered by Scikit-Learn")

    try:
        pipeline = load_model()
    except FileNotFoundError:
        st.error(
            "Model file `sentiment_pipeline.joblib` was not found. "
            "Please place it in the same directory as `app.py`."
        )
        st.stop()
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.stop()

    tab_single, tab_batch = st.tabs(["🔍 Single Review", "📊 Batch (CSV)"])

    # ---------------- SINGLE REVIEW ----------------
    with tab_single:
        st.subheader("Analyze a single review")
        text = st.text_area(
            "Enter a review (at least 3 words):",
            height=150,
            placeholder="e.g. This movie was absolutely fantastic and moving.",
        )

        if st.button("Analyze", type="primary", key="analyze_single"):
            if not is_valid_text(text):
                st.warning(
                    "⚠️ Please enter at least 3 words so the model has enough "
                    "context to make a prediction."
                )
            else:
                with st.spinner("Analyzing..."):
                    label, confidence = get_prediction(pipeline, text)

                is_positive = label.lower() == "positive"
                box_color = "#d4edda" if is_positive else "#f8d7da"
                border_color = "#28a745" if is_positive else "#dc3545"
                emoji = "😊" if is_positive else "😞"

                st.markdown(
                    f"""
                    <div style="
                        background-color:{box_color};
                        border-left: 6px solid {border_color};
                        padding: 20px; border-radius: 8px; margin-top: 10px;">
                        <h3 style="margin:0;">{emoji} Prediction: {label.upper()}</h3>
                        <p style="margin:6px 0 0 0; font-size:16px;">
                            Confidence: <b>{confidence:.2%}</b>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.progress(min(max(confidence, 0.0), 1.0))
                st.caption("Confidence score from `predict_proba`.")

    # ---------------- BATCH ----------------
    with tab_batch:
        st.subheader("Batch analyze a CSV file")
        uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

        if uploaded is None:
            st.info("Upload a CSV that contains at least one text column.")
            return

        # Validate file extension (file_uploader already restricts, but double-check)
        if not uploaded.name.lower().endswith(".csv"):
            st.error("❌ Invalid file type. Please upload a `.csv` file.")
            return

        # Read file
        try:
            raw_bytes = uploaded.read()
            if len(raw_bytes) == 0:
                st.error("❌ The uploaded file is empty.")
                return
            df = pd.read_csv(io.BytesIO(raw_bytes))
        except pd.errors.EmptyDataError:
            st.error("❌ The CSV file has no data or headers.")
            return
        except pd.errors.ParserError as e:
            st.error(f"❌ Could not parse the CSV file: {e}")
            return
        except Exception as e:
            st.error(f"❌ Unexpected error reading file: {e}")
            return

        if df.shape[0] == 0:
            st.error("❌ The CSV file contains no rows.")
            return
        if df.shape[1] == 0:
            st.error("❌ The CSV file contains no columns.")
            return

        # Column picker
        text_col = st.selectbox("Select the text column:", df.columns.tolist())

        # Drop blank rows in that column
        working = df.copy()
        working[text_col] = working[text_col].astype(str).str.strip()
        blank_mask = working[text_col].isin(["", "nan", "None"])
        n_blank = int(blank_mask.sum())
        if n_blank > 0:
            st.warning(f"⚠️ {n_blank} row(s) with blank text will be skipped.")
        working = working[~blank_mask].reset_index(drop=True)

        if working.empty:
            st.error("❌ No usable rows remain after removing blanks.")
            return

        if st.button("Run batch prediction", type="primary", key="run_batch"):
            with st.spinner(f"Scoring {len(working)} rows..."):
                texts = working[text_col].tolist()
                preds = pipeline.predict(texts)

                if hasattr(pipeline, "predict_proba"):
                    probas = pipeline.predict_proba(texts)
                    classes = list(pipeline.classes_)
                    confidences = [
                        float(probas[i][classes.index(preds[i])])
                        for i in range(len(preds))
                    ]
                else:
                    confidences = [float("nan")] * len(preds)

                working["prediction"] = [normalize_label(pred) for pred in preds]
                working["confidence"] = confidences

            st.success(f"✅ Scored {len(working)} rows.")

            # Table
            st.dataframe(working, use_container_width=True)

            # Chart
            st.subheader("Prediction distribution")
            counts = working["prediction"].astype(str).value_counts()
            chart_data = pd.DataFrame(
                {
                    "sentiment": ["Positive", "Negative"],
                    "count": [
                        int(counts.get("Positive", 0)),
                        int(counts.get("Negative", 0)),
                    ],
                }
            )

            col1, col2 = st.columns(2)
            with col1:
                st.bar_chart(chart_data, x="sentiment", y="count")
            with col2:
                # Pie chart using matplotlib to avoid extra deps if possible
                try:
                    import matplotlib.pyplot as plt

                    fig, ax = plt.subplots()
                    ax.pie(
                        chart_data["count"].values,
                        labels=chart_data["sentiment"].tolist(),
                        colors=["#2ca02c", "#d62728"],
                        autopct="%1.1f%%",
                        startangle=90,
                    )
                    ax.axis("equal")
                    st.pyplot(fig)
                except Exception:
                    st.info("Pie chart unavailable (matplotlib not installed).")

            # Download
            csv_bytes = working.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download results as CSV",
                data=csv_bytes,
                file_name="sentiment_results.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()