# 🏠 Real Estate Valuation System

### AI-Powered Property Price Prediction with Explainable AI

An intelligent real estate valuation application that predicts residential property prices using Machine Learning and explains its predictions using Explainable AI (SHAP).

Users can enter property characteristics and receive an estimated property value along with insights into the features influencing the prediction.

## 📌 Project Overview

The Real Estate Valuation System is built using Python, Machine Learning, and Streamlit. It uses the Ames Housing dataset to train and evaluate multiple regression models and selects a tuned Gradient Boosting model for property price prediction.

The application also integrates SHAP (SHapley Additive exPlanations) to make model predictions more interpretable.

## 🖥️ Application Screenshots

### 1. Dashboard Overview
![Dashboard Overview](screenshots/01_overview.png)

### 2. Property Input Form
![Property Input Form](screenshots/02_property_input.png)

### 3. Property Price Prediction
![Property Price Prediction](screenshots/03_prediction.png)

### 4. SHAP Explainability Analysis
![SHAP Analysis](screenshots/04_shap_analysis.jpeg)

## ✨ Key Features

- 🏡 **Property Price Prediction:** Estimates property prices based on selected property characteristics.
- 🤖 **Machine Learning:** Uses a tuned Gradient Boosting regression model.
- 📊 **Explainable AI:** Uses SHAP to explain individual predictions.
- 📈 **Feature Contribution Analysis:** Visualizes features that increase or decrease predicted prices.
- 🖥️ **Interactive Dashboard:** Built using Streamlit.
- 📋 **Property Information:** Displays the entered property details alongside the prediction.

## 🧠 Machine Learning Workflow

1. Dataset loading and exploration
2. Data cleaning and preprocessing
3. Feature engineering
4. Train-test splitting
5. Model training
6. Model evaluation
7. Hyperparameter tuning using GridSearchCV
8. Final model selection
9. SHAP-based explainability
10. Model serialization and application development

## 📊 Machine Learning Model

The project evaluates multiple regression algorithms:

- Linear Regression
- Random Forest
- Gradient Boosting
- LightGBM

**Selected Model:** Gradient Boosting

The final model was selected based on cross-validation RMSE among the evaluated models.

## 🔍 Explainable AI — SHAP

SHAP is integrated to help users understand individual predictions.

The dashboard includes:

- SHAP Waterfall Plot
- Feature Contribution Visualization

These visualizations explain how different property features influence the model's estimated price relative to its baseline prediction.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, LightGBM |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Web Application | Streamlit |
| Dataset | Ames Housing |

## 📂 Project Structure

```text
Real_Estate_AVM/
│
├── app.py
├── app_backup.py
├── requirements.txt
├── Real_Estate_AVM.ipynb
│
├── models/
│   ├── best_model.joblib
│   ├── default_input.joblib
│   ├── feature_names.json
│   └── model_information.json
│
├── reports/
│
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd Real_Estate_AVM
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```powershell
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📁 Model Artifacts

The trained model and supporting files are stored in the `models/` directory.

- `best_model.joblib` — Trained Gradient Boosting pipeline.
- `default_input.joblib` — Reference property input used by the application.
- `feature_names.json` — Feature information.
- `model_information.json` — Model metadata.

## ⚠️ Limitations

- The model is trained on the Ames Housing dataset, which represents properties in Ames, Iowa.
- Predictions are in USD.
- The current interface exposes only selected property features; other features may retain reference-row values.
- Predictions should not be treated as real-time market valuations or certified property appraisals.
- SHAP explanations describe model behavior, not guaranteed causal effects.

## 🎯 Project Objective

The objective is to demonstrate how Machine Learning and Explainable AI can be combined to build an interactive, interpretable property valuation application.

## 👥 Project Team

This project was developed collaboratively by:

1. **Sushant Tiwari**
2. **Anu**
3. **Vanshika Kushwaha**
4. **Kunal Bansal**

---

*Developed collaboratively as a Machine Learning and Explainable AI project.*