# Sentiment Analyzer

A Streamlit app that predicts whether a review is positive or negative using a saved scikit-learn pipeline. It supports analyzing one review or processing a batch of reviews from a CSV file.

## Requirements

- Python 3.9 or later
- `sentiment_pipeline.joblib` in the project directory

## Setup

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

From the project directory:

```powershell
streamlit run app.py
```

Streamlit will print a local URL to open in your browser.

## Use

- **Single Review:** Enter a review containing at least three words and select **Analyze**. The app displays the predicted sentiment and, when supported by the model, its confidence.
- **Batch (CSV):** Upload a CSV with a text column, choose that column, and run batch prediction. Results include `prediction` and `confidence` columns and can be downloaded as a CSV.

The model artifact is loaded from `sentiment_pipeline.joblib` in the same directory as `app.py`.
