# House Price Prediction & Explanation App

A Streamlit application that combines a trained XGBoost regression model with a language-model-generated explanation of a prediction.

## Overview

The application accepts eight housing-related features, predicts a price using a pre-trained model, and requests a natural-language explanation of the result.

**Important:** The project currently uses the Boston housing-style feature set described in the source code. This is an educational demonstration, not a live property valuation service. Predictions should not be treated as current market prices.

## Features

- Interactive input form built with Streamlit
- Prediction using a pre-trained XGBoost model loaded with Joblib
- Optional natural-language explanation using an OpenAI-compatible API
- Clear separation between numeric prediction and generated explanation

## Tech stack

Python · Streamlit · XGBoost · Joblib · NumPy · python-dotenv · LangChain

## Repository contents

- `app.py` — Streamlit application
- `House_Price_Prediction.ipynb` — model development notebook
- `requirements.txt` — Python dependencies
- `trained_model.pkl` — expected pre-trained model artifact (if supplied separately)

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/JavedKhaan/Price_Prediction_of_Houses_and_Explanation_App.git
cd Price_Prediction_of_Houses_and_Explanation_App
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API key

Create a local `.env` file in the project root:

```env
OPENAI_API_KEY=your_api_key_here
```

Never commit your real `.env` file or API key. The repository includes an `.env.example` template for reference.

### 5. Provide the model artifact

Place the expected `trained_model.pkl` file in the project root. The application cannot start its prediction flow without this file.

### 6. Run the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## Inputs

The application currently collects:
- Median income
- House age
- Average rooms and bedrooms
- Population
- Average occupancy
- Latitude and longitude

## Security note

A previously committed environment file was removed from the current branch. If it contained a real API key, revoke or rotate that key immediately. Removing a file from the latest commit does not erase it from Git history.

## Known limitations

- The app expects a pre-trained model artifact that may need to be supplied separately.
- The model and dataset are educational; they are not suitable for real-world property valuation without updated data and validation.
- The language-model explanation is generated text and may be inaccurate.
- Dependency compatibility and the legacy LangChain/OpenAI integration should be reviewed before deployment.
- Automated tests and a deployment workflow have not yet been added.

## Roadmap

- Add input validation and robust handling for missing API credentials
- Pin and verify dependency versions
- Add model evaluation metrics and a documented training pipeline
- Add automated tests
- Deploy a demo with secrets stored in the hosting provider's secret manager

## License

See [LICENSE.txt](LICENSE.txt).
