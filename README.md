# California Housing Value Prediction & Explanation App

A Streamlit application that predicts a California census block-group median house value with a trained XGBoost regression model. An optional OpenAI-powered explanation describes the input features and the limitations of the estimate.

## Project overview

The model is trained using scikit-learn's **California Housing dataset**. It contains 20,640 observations and eight numerical features derived from 1990 U.S. Census block groups.

**Important:** This is an educational model based on historical California data. It predicts a block-group median value, not the current market price of an individual property. It must not be used for financial or real-estate decisions.

## Features

- Interactive Streamlit interface
- XGBoost regression model loaded with Joblib
- Correct conversion of the model target (units of $100,000) into USD for display
- Optional natural-language explanation using the OpenAI API
- Numeric prediction remains available when no OpenAI API key is configured
- Clear error handling for a missing or unreadable model artifact

## Tech stack

Python · Streamlit · XGBoost · scikit-learn · Joblib · NumPy · Pandas · OpenAI API

## Repository contents

- `app.py` — Streamlit application
- `House_Price_Prediction.ipynb` — dataset exploration, model training, and evaluation
- `requirements.txt` — application and notebook dependencies
- `trained_model.pkl` — trained model artifact expected by the application
- `.env.example` — environment-variable template

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/JavedKhaan/Price_Prediction_of_Houses_and_Explanation_App.git
cd Price_Prediction_of_Houses_and_Explanation_App
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the trained model

Place `trained_model.pkl` in the repository root. The training notebook exports this file using Joblib. If it is not present, run the notebook's training and export cells first.

### 5. Configure optional AI explanations

Copy `.env.example` to `.env` and add your own key:

```env
OPENAI_API_KEY=your_api_key_here
```

The prediction feature works without an API key. The key is only needed for the optional explanation. Never commit a real `.env` file or API key.

### 6. Run the app

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## Model inputs

- Median income (MedInc)
- Median house age
- Average rooms per household
- Average bedrooms per household
- Block-group population
- Average household occupancy
- Latitude
- Longitude

## Security

A previously committed environment file was removed from the current branch. If it contained a real API key, revoke or rotate that key. Removing a file from the latest commit does not remove it from Git history.

## Current limitations and next steps

- The dataset represents California block groups from the 1990 U.S. Census, not current property listings.
- Add automated tests for input handling and prediction.
- Record verified test-set evaluation metrics in the notebook and README.
- Consider exporting the model with a versioned, documented training pipeline.
- Add a deployment workflow with secrets stored in the hosting provider's secret manager.

## License

See [LICENSE.txt](LICENSE.txt).
