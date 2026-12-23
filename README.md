# Vehicle MSRP Studio

A Streamlit app that explores a historical vehicle dataset and predicts an estimated manufacturer suggested retail price from vehicle specifications.

## Features

- Interactive MSRP estimate from vehicle specifications
- Dataset overview with price distributions, manufacturer comparisons, and year trends
- Model performance and limitations presented beside the estimate
- Saved Keras ANN and matching fitted preprocessing pipeline

## Run locally

Use Python 3.11 or another supported Python version, then install the app dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The app reads `car_MSRP.csv`, `msrp_ann.keras`, and `preprocessor.joblib` beside `app.py`.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app from the repository.
3. Select branch `main` and entrypoint `streamlit_app/app.py`.
4. Select Python 3.11 in Advanced settings and deploy.

`requirements.txt` is alongside the app entrypoint. The repo includes only the app, its model artifacts, and the supplied vehicle dataset; the class roster workbook and assignment document are not included.

## Model notes

The ANN predicts log-transformed MSRP, then converts the result back to USD. It uses an 80/20 seeded split after exact duplicate removal. Numerical predictors are median-imputed and standardized; categorical predictors are mode-imputed and one-hot encoded. `Model` is excluded because of its high number of unique labels.

On the held-out test set, the main configuration had MAE **$7,925**, RMSE **$19,344**, and R² **0.923**. The large gap between MAE and RMSE indicates occasional larger errors. The displayed test MAE is a historical benchmark, not a prediction interval. The data do not include condition, trim-level options, location, or current market supply, so estimates are for educational use and should be checked against current listings.
