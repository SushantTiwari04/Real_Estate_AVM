
import json
from pathlib import Path
from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import plotly.express as px

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Real Estate Valuation System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
DEFAULT_INPUT_PATH = BASE_DIR / "models" / "default_input.joblib"
FEATURE_NAMES_PATH = BASE_DIR / "models" / "feature_names.json"
MODEL_INFO_PATH = BASE_DIR / "models" / "model_information.json"
DATASET_PATH = BASE_DIR / "ames_housing.csv"
CSS_PATH = BASE_DIR / "assets" / "style.css"


# ============================================================
# 3. LOAD CSS
# ============================================================

def load_css():

    if CSS_PATH.exists():

        with open(CSS_PATH, encoding="utf-8") as file:

            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )


load_css()


# ============================================================
# 4. LOAD PROJECT FILES
# ============================================================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_default_input():

    data = joblib.load(DEFAULT_INPUT_PATH)

    if isinstance(data, pd.Series):
        data = data.to_frame().T

    return data


@st.cache_data
def load_feature_names():

    if FEATURE_NAMES_PATH.exists():

        with open(FEATURE_NAMES_PATH, encoding="utf-8") as file:
            return json.load(file)

    return []


@st.cache_data
def load_model_info():

    if MODEL_INFO_PATH.exists():

        with open(MODEL_INFO_PATH, encoding="utf-8") as file:
            return json.load(file)

    return {}


@st.cache_data
def load_dataset():

    if DATASET_PATH.exists():
        return pd.read_csv(DATASET_PATH)

    return pd.DataFrame()


try:

    pipeline = load_model()
    default_input = load_default_input()
    feature_names = load_feature_names()
    model_info = load_model_info()
    df = load_dataset()

except Exception as error:

    st.error(f"Unable to load project files: {error}")

    st.info(
        "Check that the models folder contains best_model.joblib "
        "and default_input.joblib."
    )

    st.stop()


# ============================================================
# 5. MODEL AND DATA HELPERS
# ============================================================

def get_pipeline_steps():

    if hasattr(pipeline, "named_steps"):
        return pipeline.named_steps

    return {}


def predict_property(property_data):

    prediction = pipeline.predict(property_data)

    price = float(prediction[0])

    if not np.isfinite(price):
        raise ValueError("The model returned an invalid prediction.")

    return price


def format_price(value):

    return f"${value:,.2f}"


def build_property_data(values):

    """
    Start with the saved default model row.
    Replace the features entered by the user.
    Other model features retain their saved default values.
    """

    property_data = default_input.copy()

    if isinstance(property_data, pd.Series):
        property_data = property_data.to_frame().T

    property_data = property_data.copy()

    for column, value in values.items():

        if column in property_data.columns:
            property_data.loc[:, column] = value

    # Update engineered features if they exist.

    if "TotalArea" in property_data.columns:

        property_data.loc[:, "TotalArea"] = (
            values.get("GrLivArea", property_data["GrLivArea"].iloc[0])
            + values.get("TotalBsmtSF", 0)
        )

    if (
        "HouseAge" in property_data.columns
        and "YrSold" in property_data.columns
    ):

        sale_year = int(property_data["YrSold"].iloc[0])
        year_built = int(values.get("YearBuilt", 2000))

        property_data.loc[:, "HouseAge"] = max(
            0, sale_year - year_built
        )

    return property_data


def validate_property_data(property_data):

    required_fields = [
        "OverallQual",
        "GrLivArea",
        "GarageCars",
        "TotalBsmtSF",
        "YearBuilt",
        "FullBath",
        "BedroomAbvGr",
        "LotArea"
    ]

    for field in required_fields:

        if field not in property_data.columns:
            return False, f"Missing required feature: {field}"

        value = pd.to_numeric(
            property_data[field].iloc[0],
            errors="coerce"
        )

        if pd.isna(value) or not np.isfinite(value):
            return False, f"{field} must contain a valid number."

    row = property_data.iloc[0]

    limits = {
        "OverallQual": (1, 10),
        "GrLivArea": (300, 10000),
        "GarageCars": (0, 5),
        "TotalBsmtSF": (0, 5000),
        "YearBuilt": (1800, datetime.now().year),
        "FullBath": (0, 5),
        "BedroomAbvGr": (0, 10),
        "LotArea": (500, 100000)
    }

    for field, (minimum, maximum) in limits.items():

        value = float(row[field])

        if not minimum <= value <= maximum:

            return (
                False,
                f"{field} must be between {minimum} and {maximum}."
            )

    return True, "Property details validated successfully."


def get_neighborhoods():

    if (
        not df.empty
        and "Neighborhood" in df.columns
    ):

        values = (
            df["Neighborhood"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        return sorted(values)

    if "Neighborhood" in default_input.columns:

        return sorted(
            default_input["Neighborhood"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

    return []


# ============================================================
# 6. PROPERTY INPUT FORM
# ============================================================

def render_property_inputs(
    prefix,
    title="Property Details"
):

    st.subheader(title)

    with st.form(key=f"{prefix}_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            overall_qual = st.slider(
                "Overall Quality",
                min_value=1,
                max_value=10,
                value=7,
                key=f"{prefix}_quality"
            )

            living_area = st.number_input(
                "Living Area (sq ft)",
                min_value=300,
                max_value=10000,
                value=1500,
                step=50,
                key=f"{prefix}_living"
            )

            garage_cars = st.number_input(
                "Garage Capacity",
                min_value=0,
                max_value=5,
                value=2,
                key=f"{prefix}_garage"
            )

        with col2:

            basement_area = st.number_input(
                "Basement Area (sq ft)",
                min_value=0,
                max_value=5000,
                value=800,
                step=50,
                key=f"{prefix}_basement"
            )

            year_built = st.number_input(
                "Year Built",
                min_value=1800,
                max_value=datetime.now().year,
                value=2000,
                key=f"{prefix}_year"
            )

            full_bath = st.number_input(
                "Full Bathrooms",
                min_value=0,
                max_value=5,
                value=2,
                key=f"{prefix}_bath"
            )

        with col3:

            bedrooms = st.number_input(
                "Bedrooms",
                min_value=0,
                max_value=10,
                value=3,
                key=f"{prefix}_bedrooms"
            )

            lot_area = st.number_input(
                "Lot Area (sq ft)",
                min_value=500,
                max_value=100000,
                value=8000,
                step=100,
                key=f"{prefix}_lot"
            )

            neighborhoods = get_neighborhoods()

            if neighborhoods:

                default_neighborhood = (
                    "NAmes"
                    if "NAmes" in neighborhoods
                    else neighborhoods[0]
                )

                neighborhood = st.selectbox(
                    "Neighborhood",
                    neighborhoods,
                    index=neighborhoods.index(default_neighborhood),
                    key=f"{prefix}_neighborhood"
                )

            else:

                neighborhood = None

                st.caption(
                    "Neighborhood data is unavailable."
                )

        submitted = st.form_submit_button(
            "Generate Valuation",
            use_container_width=True
        )

    values = {
        "OverallQual": overall_qual,
        "GrLivArea": living_area,
        "GarageCars": garage_cars,
        "TotalBsmtSF": basement_area,
        "YearBuilt": year_built,
        "FullBath": full_bath,
        "BedroomAbvGr": bedrooms,
        "LotArea": lot_area
    }

    if neighborhood is not None:
        values["Neighborhood"] = neighborhood

    property_data = build_property_data(values)

    return submitted, property_data


# ============================================================
# 7. SHAP EXPLANATION
# ============================================================

def get_shap_explanation(property_data):

    try:

        steps = get_pipeline_steps()

        preprocessor = steps.get("preprocessor")
        estimator = steps.get("model")

        if preprocessor is None or estimator is None:
            return None

        transformed_data = preprocessor.transform(property_data)

        if hasattr(transformed_data, "toarray"):
            transformed_data = transformed_data.toarray()

        transformed_data = np.asarray(
            transformed_data,
            dtype=np.float64
        )

        names = list(
            preprocessor.get_feature_names_out()
        )

        explainer = shap.TreeExplainer(estimator)

        shap_values = explainer.shap_values(
            transformed_data
        )

        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        contributions = np.asarray(shap_values)

        if contributions.ndim > 1:
            contributions = contributions[0]

        contributions = contributions.reshape(-1)

        if len(names) != len(contributions):
            return None

        explanation = pd.DataFrame({
            "Feature": names,
            "Impact": contributions
        })

        explanation["Absolute Impact"] = (
            explanation["Impact"].abs()
        )

        explanation = explanation.sort_values(
            "Absolute Impact",
            ascending=False
        ).head(10)

        return explanation

    except Exception as error:

        st.warning(
            f"SHAP explanation could not be generated: {error}"
        )

        return None


# ============================================================
# 8. INDIVIDUAL VALUATION PDF
# ============================================================

def create_valuation_pdf(
    property_data,
    predicted_price,
    explanation=None
):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        fontSize=20
    )

    story = []

    story.append(
        Paragraph(
            "REAL ESTATE VALUATION REPORT",
            title_style
        )
    )

    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Estimated Property Value",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            f"<b>{format_price(predicted_price)}</b>",
            styles["Heading1"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Property Information",
            styles["Heading2"]
        )
    )

    selected_fields = [
        "OverallQual",
        "GrLivArea",
        "GarageCars",
        "TotalBsmtSF",
        "YearBuilt",
        "FullBath",
        "BedroomAbvGr",
        "LotArea",
        "Neighborhood"
    ]

    table_data = [["Feature", "Value"]]

    for field in selected_fields:

        if field in property_data.columns:

            value = property_data.iloc[0][field]

            table_data.append([
                escape(str(field)),
                escape(str(value))
            ])

    property_table = Table(
        table_data,
        colWidths=[220, 220]
    )

    property_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ])
    )

    story.append(property_table)
    story.append(Spacer(1, 20))

    if explanation is not None and not explanation.empty:

        story.append(
            Paragraph(
                "SHAP Feature Contributions",
                styles["Heading2"]
            )
        )

        shap_data = [["Feature", "Impact"]]

        for _, row in explanation.iterrows():

            shap_data.append([
                escape(str(row["Feature"])),
                f"{row['Impact']:.4f}"
            ])

        shap_table = Table(
            shap_data,
            colWidths=[300, 140]
        )

        shap_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6)
            ])
        )

        story.append(shap_table)
        story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "<b>Disclaimer:</b> This report provides an estimated "
            "property value based on a machine learning model. "
            "It is for educational and informational purposes only "
            "and is not a professional property appraisal.",
            styles["Normal"]
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer


# ============================================================
# 9. PROPERTY COMPARISON PDF
# ============================================================

def create_comparison_pdf(property_results):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=35,
        leftMargin=35,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ComparisonTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D")
    )

    story = []

    story.append(
        Paragraph(
            "PROPERTY COMPARISON REPORT",
            title_style
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))

    table_data = [
        ["Property", "Estimated Value", "Quality", "Living Area"]
    ]

    for result in property_results:

        data = result["data"]

        table_data.append([
            escape(str(result["name"])),
            format_price(result["price"]),
            str(data.iloc[0].get("OverallQual", "")),
            str(data.iloc[0].get("GrLivArea", ""))
        ])

    table = Table(
        table_data,
        colWidths=[110, 150, 80, 100]
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ])
    )

    story.append(table)
    story.append(Spacer(1, 20))

    highest = max(
        property_results,
        key=lambda item: item["price"]
    )

    lowest = min(
        property_results,
        key=lambda item: item["price"]
    )

    story.append(
        Paragraph(
            f"<b>Highest Estimated Value:</b> "
            f"{escape(str(highest['name']))} - "
            f"{format_price(highest['price'])}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 8))

    story.append(
        Paragraph(
            f"<b>Lowest Estimated Value:</b> "
            f"{escape(str(lowest['name']))} - "
            f"{format_price(lowest['price'])}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "<b>Disclaimer:</b> These values are model-generated "
            "estimates for educational purposes and are not "
            "professional property appraisals.",
            styles["Normal"]
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer


# ============================================================
# 10. SESSION STATE
# ============================================================

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

if "comparison_results" not in st.session_state:
    st.session_state["comparison_results"] = {}


# ============================================================
# 11. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.title("🏠 Real Estate AVM")

    st.caption("AI-Powered Property Valuation System")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Home Dashboard",
            "Property Valuation",
            "Property Comparison",
            "Location Analytics",
            "Price Analysis",
            "Prediction History",
            "Model Performance",
            "SHAP Explainability",
            "About Project"
        ],
        key="main_navigation"
    )

    st.divider()

    st.caption("Machine Learning Project")
    st.caption("Dataset: Ames Housing")
    st.caption("Selected Model: Gradient Boosting")


# ============================================================
# 12. HOME DASHBOARD
# ============================================================

if page == "Home Dashboard":

    st.title("🏠 Real Estate Valuation System")

    st.markdown("### Property Analytics & Prediction Dashboard")

    st.write(
        "Monitor property valuations, explore prediction trends "
        "and review your recent property analysis."
    )

    st.divider()

    # Use actual predictions generated during this Streamlit session.
    history = st.session_state["prediction_history"]
    history_df = pd.DataFrame(history)

    # --------------------------------------------------------
    # 1. LIVE PREDICTION METRICS
    # --------------------------------------------------------

    st.subheader("📊 Prediction Overview")

    if not history_df.empty:
        total_predictions = len(history_df)
        average_price = history_df["Estimated Price"].mean()
        highest_price = history_df["Estimated Price"].max()
    else:
        total_predictions = 0
        average_price = 0
        highest_price = 0

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Predictions", f"{total_predictions:,}")

    with col2:
        st.metric("Average Property Value", format_price(average_price))

    with col3:
        st.metric("Highest Property Value", format_price(highest_price))

    st.divider()

    # --------------------------------------------------------
    # 2. ALL PROPERTY PREDICTIONS
    # --------------------------------------------------------

    st.subheader("🏡 All Property Predictions")

    if not history_df.empty:
        display_df = history_df.copy()
        display_df["Estimated Price"] = display_df["Estimated Price"].apply(format_price)

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info(
            "No predictions available yet. Visit Property Valuation "
            "and generate your first prediction."
        )

    st.divider()

    # --------------------------------------------------------
    # 3. PROPERTY VALUATION CHART
    # --------------------------------------------------------

    st.subheader("📈 Property Valuation Trends")

    if not history_df.empty:
        chart_df = history_df.copy()

        fig = px.bar(
            chart_df.iloc[::-1],
            x="Date",
            y="Estimated Price",
            color="Neighborhood",
            hover_data=[
                "Overall Quality",
                "Living Area",
                "Bedrooms",
                "Year Built"
            ],
            title="Property Valuation History",
            labels={
                "Estimated Price": "Estimated Value ($)",
                "Date": "Prediction Date",
                "Neighborhood": "Neighborhood"
            }
        )

        fig.update_layout(
            template="plotly_white",
            xaxis_tickangle=-35,
            yaxis_tickprefix="$",
            yaxis_tickformat=",.0f",
            margin=dict(l=20, r=20, t=60, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(
            "Your valuation chart will appear here after generating "
            "property predictions."
        )

    st.divider()

    # --------------------------------------------------------
    # 4. RECENT PREDICTION ACTIVITY
    # --------------------------------------------------------

    st.subheader("🕒 Recent Prediction Activity")

    if not history_df.empty:
        recent_df = history_df.head(5)

        for _, prediction in recent_df.iterrows():
            col1, col2 = st.columns([3, 1])

            with col1:
                st.markdown(
                    f"**🏡 {prediction['Neighborhood']}**\n\n"
                    f"{prediction['Date']} · "
                    f"Quality: {prediction['Overall Quality']} · "
                    f"Living Area: {prediction['Living Area']} sq ft"
                )

            with col2:
                st.markdown(
                    f"**{format_price(prediction['Estimated Price'])}**"
                )

            st.divider()
    else:
        st.info(
            "No recent activity. Your latest predictions will appear here."
        )

    # --------------------------------------------------------
    # 5. PROJECT INFORMATION
    # --------------------------------------------------------

    st.subheader("⚙️ Project Information")

    info_col1, info_col2, info_col3 = st.columns(3)

    with info_col1:
        st.metric("Prediction Model", "Gradient Boosting")

    with info_col2:
        st.metric("Machine Learning Models", "3 Evaluated")

    with info_col3:
        st.metric("Explainable AI", "SHAP")

    st.divider()

    # --------------------------------------------------------
    # 6. QUICK ACCESS
    # --------------------------------------------------------

    st.subheader("🚀 Quick Access")

    quick_col1, quick_col2 = st.columns(2)

    with quick_col1:
        st.markdown(
            """
            <div class="feature-card">
                <h3>🏡 Property Valuation</h3>
                <p>Enter property details and generate a
                machine learning-based price estimate.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with quick_col2:
        st.markdown(
            """
            <div class="feature-card">
                <h3>⚖️ Property Comparison</h3>
                <p>Compare estimated values of two or three
                residential properties.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.caption(
        "Currency: USD. Predictions are model-generated estimates "
        "based on the Ames Housing dataset, not certified appraisals."
    )


# 13. PROPERTY VALUATION
# ============================================================

elif page == "Property Valuation":

    st.title("🏡 Property Valuation")

    st.write(
        "Enter property details to estimate its value."
    )

    submitted, property_data = render_property_inputs(
        "valuation",
        "Enter Property Details"
    )

    if submitted:

        is_valid, validation_message = validate_property_data(
            property_data
        )

        if not is_valid:

            st.error(validation_message)

        else:

            try:

                predicted_price = predict_property(property_data)

                if predicted_price <= 0:
                    raise ValueError("Predicted price must be positive.")

                explanation = get_shap_explanation(property_data)

                st.session_state["last_valuation_data"] = (
                    property_data.copy()
                )

                st.session_state["last_valuation_price"] = (
                    predicted_price
                )

                st.session_state["last_valuation_explanation"] = (
                    explanation
                )

                history_entry = {
                    "Date": datetime.now().strftime(
                        "%d-%m-%Y %I:%M %p"
                    ),
                    "Estimated Price": predicted_price,
                    "Neighborhood": property_data.iloc[0].get(
                        "Neighborhood", "Unknown"
                    ),
                    "Overall Quality": property_data.iloc[0]["OverallQual"],
                    "Living Area": property_data.iloc[0]["GrLivArea"],
                    "Bedrooms": property_data.iloc[0]["BedroomAbvGr"],
                    "Year Built": property_data.iloc[0]["YearBuilt"]
                }

                st.session_state["prediction_history"].insert(
                    0,
                    history_entry
                )

                st.session_state["prediction_history"] = (
                    st.session_state["prediction_history"][:100]
                )

                st.success(
                    "Property valuation completed successfully!"
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

    # Display the saved valuation after submission.

    if "last_valuation_price" in st.session_state:

        predicted_price = st.session_state[
            "last_valuation_price"
        ]

        property_data = st.session_state[
            "last_valuation_data"
        ]

        explanation = st.session_state.get(
            "last_valuation_explanation"
        )

        st.divider()

        st.subheader("💰 Estimated Property Value")

        st.metric(
            "Predicted Property Price",
            format_price(predicted_price)
        )

        st.caption("Model: Gradient Boosting")

        st.divider()

        st.subheader("📋 Property Summary")

        summary_fields = [
            "OverallQual",
            "GrLivArea",
            "GarageCars",
            "TotalBsmtSF",
            "YearBuilt",
            "FullBath",
            "BedroomAbvGr",
            "LotArea",
            "Neighborhood"
        ]

        available_fields = [
            field for field in summary_fields
            if field in property_data.columns
        ]

        st.dataframe(
            property_data[available_fields],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("📊 Property Characteristics")

        characteristic_data = pd.DataFrame({
            "Feature": [
                "Living Area",
                "Basement Area",
                "Lot Area",
                "Bedrooms",
                "Bathrooms"
            ],
            "Value": [
                property_data.iloc[0]["GrLivArea"],
                property_data.iloc[0]["TotalBsmtSF"],
                property_data.iloc[0]["LotArea"],
                property_data.iloc[0]["BedroomAbvGr"],
                property_data.iloc[0]["FullBath"]
            ]
        })

        fig_characteristics = px.bar(
            characteristic_data,
            x="Feature",
            y="Value",
            title="Entered Property Characteristics"
        )

        fig_characteristics.update_layout(
            template="plotly_white"
        )

        st.plotly_chart(
            fig_characteristics,
            use_container_width=True
        )

        st.divider()

        st.subheader("🔍 SHAP Explainability")

        if explanation is not None and not explanation.empty:

            fig = px.bar(
                explanation.sort_values("Impact"),
                x="Impact",
                y="Feature",
                orientation="h",
                color="Impact",
                title="Feature Contribution to Property Price"
            )

            fig.update_layout(
                template="plotly_white",
                xaxis_title="SHAP Value",
                yaxis_title="Property Feature"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "SHAP explanation is currently unavailable."
            )

        st.divider()

        st.subheader("📄 Download Valuation Report")

        pdf = create_valuation_pdf(
            property_data,
            predicted_price,
            explanation
        )

        st.download_button(
            "Download Valuation Report PDF",
            data=pdf,
            file_name="property_valuation_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )


# ============================================================
# 14. PROPERTY COMPARISON
# ============================================================

elif page == "Property Comparison":

    st.title("🏘️ Property Comparison")

    st.write(
        "Compare the estimated values of two or three properties."
    )

    number_of_properties = st.radio(
        "Number of Properties",
        [2, 3],
        horizontal=True,
        key="comparison_count"
    )

    results = st.session_state["comparison_results"]

    if number_of_properties == 2:
        results.pop(3, None)

    st.divider()

    comparison_cols = st.columns(number_of_properties)

    for index in range(1, number_of_properties + 1):

        with comparison_cols[index - 1]:

            submitted, property_data = render_property_inputs(
                f"comparison_{index}",
                f"Property {index}"
            )

            if submitted:

                is_valid, message = validate_property_data(
                    property_data
                )

                if not is_valid:

                    st.error(message)

                else:

                    try:

                        price = predict_property(property_data)

                        results[index] = {
                            "name": f"Property {index}",
                            "data": property_data.copy(),
                            "price": price
                        }

                        st.success(
                            f"Property {index} saved successfully!"
                        )

                    except Exception as error:

                        st.error(
                            f"Prediction failed: {error}"
                        )

    st.divider()

    st.subheader("Submitted Properties")

    for index in range(1, number_of_properties + 1):

        if index in results:

            st.metric(
                f"Property {index} Estimated Value",
                format_price(results[index]["price"])
            )

        else:

            st.info(
                f"Property {index} has not been submitted yet."
            )

    if all(
        index in results
        for index in range(1, number_of_properties + 1)
    ):

        property_results = [
            results[index]
            for index in range(1, number_of_properties + 1)
        ]

        st.divider()

        st.subheader("Comparison Results")

        metric_cols = st.columns(number_of_properties)

        for index, result in enumerate(property_results):

            with metric_cols[index]:

                st.metric(
                    result["name"],
                    format_price(result["price"])
                )

        chart_data = pd.DataFrame({
            "Property": [
                result["name"]
                for result in property_results
            ],
            "Estimated Price": [
                result["price"]
                for result in property_results
            ]
        })

        fig = px.bar(
            chart_data,
            x="Property",
            y="Estimated Price",
            color="Property",
            text_auto=".2s",
            title="Estimated Property Value Comparison"
        )

        fig.update_layout(
            template="plotly_white",
            showlegend=False,
            yaxis_title="Estimated Price ($)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Property Details")

        comparison_table = []

        for result in property_results:

            row = {
                "Property": result["name"],
                "Estimated Price": format_price(result["price"])
            }

            for column in [
                "OverallQual",
                "GrLivArea",
                "GarageCars",
                "TotalBsmtSF",
                "YearBuilt",
                "FullBath",
                "BedroomAbvGr",
                "LotArea",
                "Neighborhood"
            ]:

                if column in result["data"].columns:

                    row[column] = (
                        result["data"].iloc[0][column]
                    )

            comparison_table.append(row)

        st.dataframe(
            pd.DataFrame(comparison_table),
            use_container_width=True,
            hide_index=True
        )

        highest = max(
            property_results,
            key=lambda item: item["price"]
        )

        lowest = min(
            property_results,
            key=lambda item: item["price"]
        )

        st.success(
            f"{highest['name']} has the highest estimated value: "
            f"{format_price(highest['price'])}"
        )

        st.info(
            "Difference between highest and lowest estimates: "
            f"{format_price(highest['price'] - lowest['price'])}"
        )

        comparison_pdf = create_comparison_pdf(
            property_results
        )

        st.download_button(
            "📄 Download Comparison Report PDF",
            data=comparison_pdf,
            file_name="property_comparison_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    else:

        submitted_count = sum(
            index in results
            for index in range(1, number_of_properties + 1)
        )

        st.warning(
            f"Submit all {number_of_properties} properties to see "
            f"the comparison. Submitted: {submitted_count}/"
            f"{number_of_properties}."
        )

    if st.button(
        "🔄 Start New Comparison",
        use_container_width=True
    ):

        st.session_state["comparison_results"] = {}

        st.rerun()


# ============================================================
# 15. LOCATION ANALYTICS
# ============================================================

elif page == "Location Analytics":

    st.title("📍 Location Analytics")

    st.write(
        "Analyze property prices and housing trends "
        "across different neighborhoods."
    )

    if (
        df.empty
        or "Neighborhood" not in df.columns
        or "SalePrice" not in df.columns
    ):

        st.warning(
            "Neighborhood or sale price dataset is unavailable."
        )

    else:

        neighborhood_data = df.copy()

        neighborhood_data["Neighborhood"] = (
            neighborhood_data["Neighborhood"].astype(str)
        )

        neighborhoods = sorted(
            neighborhood_data["Neighborhood"].dropna().unique()
        )

        selected_neighborhoods = st.multiselect(
            "Select Neighborhoods",
            neighborhoods,
            default=neighborhoods
        )

        min_price = int(
            neighborhood_data["SalePrice"].min()
        )

        max_price = int(
            neighborhood_data["SalePrice"].max()
        )

        price_range = st.slider(
            "Sale Price Range",
            min_value=min_price,
            max_value=max_price,
            value=(min_price, max_price),
            step=1000
        )

        filtered_data = neighborhood_data[
            neighborhood_data["Neighborhood"].isin(
                selected_neighborhoods
            )
            & neighborhood_data["SalePrice"].between(
                price_range[0],
                price_range[1]
            )
        ]

        st.divider()

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Properties",
                f"{len(filtered_data):,}"
            )

        with col2:

            average_price = (
                filtered_data["SalePrice"].mean()
                if not filtered_data.empty else 0
            )

            st.metric(
                "Average Price",
                format_price(average_price)
            )

        with col3:

            median_price = (
                filtered_data["SalePrice"].median()
                if not filtered_data.empty else 0
            )

            st.metric(
                "Median Price",
                format_price(median_price)
            )

        with col4:

            highest_price = (
                filtered_data["SalePrice"].max()
                if not filtered_data.empty else 0
            )

            st.metric(
                "Highest Price",
                format_price(highest_price)
            )

        if filtered_data.empty:

            st.warning(
                "No properties match the selected filters."
            )

        else:

            neighborhood_summary = (
                filtered_data.groupby("Neighborhood")
                .agg(
                    Property_Count=("SalePrice", "count"),
                    Average_Price=("SalePrice", "mean"),
                    Median_Price=("SalePrice", "median"),
                    Minimum_Price=("SalePrice", "min"),
                    Maximum_Price=("SalePrice", "max")
                )
                .reset_index()
                .sort_values(
                    "Average_Price",
                    ascending=False
                )
            )

            st.divider()

            st.subheader("Average Price by Neighborhood")

            fig_average = px.bar(
                neighborhood_summary,
                x="Neighborhood",
                y="Average_Price",
                color="Average_Price",
                text_auto=".2s",
                title="Average Property Price"
            )

            fig_average.update_layout(
                template="plotly_white",
                xaxis_title="Neighborhood",
                yaxis_title="Average Price ($)"
            )

            st.plotly_chart(
                fig_average,
                use_container_width=True
            )

            st.subheader("Property Count by Neighborhood")

            fig_count = px.bar(
                neighborhood_summary.sort_values(
                    "Property_Count",
                    ascending=False
                ),
                x="Neighborhood",
                y="Property_Count",
                color="Property_Count",
                text_auto=True,
                title="Number of Properties"
            )

            fig_count.update_layout(
                template="plotly_white",
                xaxis_title="Neighborhood",
                yaxis_title="Property Count"
            )

            st.plotly_chart(
                fig_count,
                use_container_width=True
            )

            st.subheader("Property Price Distribution")

            fig_box = px.box(
                filtered_data,
                x="Neighborhood",
                y="SalePrice",
                color="Neighborhood",
                title="Price Distribution by Neighborhood"
            )

            fig_box.update_layout(
                template="plotly_white",
                showlegend=False,
                xaxis_title="Neighborhood",
                yaxis_title="Sale Price ($)"
            )

            st.plotly_chart(
                fig_box,
                use_container_width=True
            )

            st.divider()

            st.subheader("Neighborhood Summary Table")

            st.dataframe(
                neighborhood_summary.style.format({
                    "Average_Price": "${:,.2f}",
                    "Median_Price": "${:,.2f}",
                    "Minimum_Price": "${:,.2f}",
                    "Maximum_Price": "${:,.2f}"
                }),
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader("Individual Neighborhood Analysis")

            selected_one = st.selectbox(
                "Choose a Neighborhood",
                sorted(
                    filtered_data["Neighborhood"].unique()
                )
            )

            individual_data = filtered_data[
                filtered_data["Neighborhood"] == selected_one
            ]

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Average Price",
                    format_price(
                        individual_data["SalePrice"].mean()
                    )
                )

            with col2:

                st.metric(
                    "Median Price",
                    format_price(
                        individual_data["SalePrice"].median()
                    )
                )

            with col3:

                st.metric(
                    "Property Count",
                    len(individual_data)
                )


# ============================================================
# 16. PRICE ANALYSIS
# ============================================================

elif page == "Price Analysis":

    st.title("📈 Property Price Analysis")

    st.write(
        "Explore historical property prices, living areas "
        "and neighborhood-level trends."
    )

    if df.empty or "SalePrice" not in df.columns:

        st.warning("Sale price dataset is unavailable.")

    else:

        analysis_data = df.copy()

        st.subheader("Dataset Price Statistics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Average Price",
                format_price(
                    analysis_data["SalePrice"].mean()
                )
            )

        with col2:

            st.metric(
                "Median Price",
                format_price(
                    analysis_data["SalePrice"].median()
                )
            )

        with col3:

            st.metric(
                "Minimum Price",
                format_price(
                    analysis_data["SalePrice"].min()
                )
            )

        with col4:

            st.metric(
                "Maximum Price",
                format_price(
                    analysis_data["SalePrice"].max()
                )
            )

        st.divider()

        st.subheader("Sale Price Distribution")

        fig_hist = px.histogram(
            analysis_data,
            x="SalePrice",
            nbins=40,
            title="Distribution of Property Sale Prices",
            labels={
                "SalePrice": "Sale Price ($)"
            }
        )

        fig_hist.update_layout(
            template="plotly_white"
        )

        st.plotly_chart(
            fig_hist,
            use_container_width=True
        )

        if "Neighborhood" in analysis_data.columns:

            st.divider()

            st.subheader("Average Price by Neighborhood")

            neighborhood_prices = (
                analysis_data.groupby("Neighborhood")["SalePrice"]
                .mean()
                .sort_values(ascending=False)
                .reset_index()
            )

            fig_neighborhood = px.bar(
                neighborhood_prices,
                x="Neighborhood",
                y="SalePrice",
                color="SalePrice",
                title="Average Property Price by Neighborhood",
                labels={
                    "SalePrice": "Average Sale Price ($)"
                }
            )

            fig_neighborhood.update_layout(
                template="plotly_white",
                xaxis_tickangle=-45
            )

            st.plotly_chart(
                fig_neighborhood,
                use_container_width=True
            )

        if "GrLivArea" in analysis_data.columns:

            st.divider()

            st.subheader("Living Area vs Sale Price")

            fig_area = px.scatter(
                analysis_data,
                x="GrLivArea",
                y="SalePrice",
                opacity=0.6,
                title="Relationship Between Living Area and Sale Price",
                labels={
                    "GrLivArea": "Living Area (sq ft)",
                    "SalePrice": "Sale Price ($)"
                }
            )

            fig_area.update_layout(
                template="plotly_white"
            )

            st.plotly_chart(
                fig_area,
                use_container_width=True
            )

        if "OverallQual" in analysis_data.columns:

            st.divider()

            st.subheader("Overall Quality vs Sale Price")

            quality_prices = (
                analysis_data.groupby("OverallQual")["SalePrice"]
                .mean()
                .reset_index()
            )

            fig_quality = px.line(
                quality_prices,
                x="OverallQual",
                y="SalePrice",
                markers=True,
                title="Average Sale Price by Overall Quality",
                labels={
                    "OverallQual": "Overall Quality",
                    "SalePrice": "Average Sale Price ($)"
                }
            )

            fig_quality.update_layout(
                template="plotly_white"
            )

            st.plotly_chart(
                fig_quality,
                use_container_width=True
            )

        st.caption(
            "Analysis is based on historical Ames Housing records "
            "and does not represent real-time market prices."
        )


# ============================================================
# 17. PREDICTION HISTORY
# ============================================================

elif page == "Prediction History":

    st.title("🕒 Prediction History")

    st.write(
        "Review property valuations generated during this session."
    )

    history = st.session_state["prediction_history"]

    if not history:

        st.info(
            "No prediction history is available. "
            "Generate a valuation first."
        )

    else:

        history_df = pd.DataFrame(history)

        st.subheader("History Summary")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Predictions",
                len(history_df)
            )

        with col2:

            st.metric(
                "Highest Estimated Price",
                format_price(
                    history_df["Estimated Price"].max()
                )
            )

        with col3:

            st.metric(
                "Average Estimated Price",
                format_price(
                    history_df["Estimated Price"].mean()
                )
            )

        st.divider()

        st.subheader("All Predictions")

        st.dataframe(
            history_df.style.format({
                "Estimated Price": "${:,.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Prediction Price Comparison")

        fig_history = px.bar(
            history_df.iloc[::-1],
            x="Date",
            y="Estimated Price",
            color="Neighborhood",
            title="Recent Property Valuations",
            labels={
                "Estimated Price": "Estimated Price ($)",
                "Date": "Prediction Date"
            }
        )

        fig_history.update_layout(
            template="plotly_white",
            xaxis_tickangle=-45
        )

        st.plotly_chart(
            fig_history,
            use_container_width=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Prediction History CSV",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        if st.button(
            "Clear Prediction History",
            use_container_width=True
        ):

            st.session_state["prediction_history"] = []

            st.rerun()

    st.caption(
        "History is stored in the current Streamlit session. "
        "It is not permanent database storage."
    )


# ============================================================
# 18. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.write(
        "Evaluation and comparison of machine learning models "
        "used in this project."
    )

    # Historical five-fold cross-validation RMSE values.

    cv_data = pd.DataFrame({
        "Model": [
            "Gradient Boosting",
            "LightGBM",
            "Random Forest"
        ],
        "Cross Validation RMSE": [
            26452.691730,
            28446.196109,
            29605.793661
        ]
    })

    best_model = cv_data.loc[
        cv_data["Cross Validation RMSE"].idxmin()
    ]

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Best CV Model",
            best_model["Model"]
        )

    with col2:

        st.metric(
            "Lowest CV RMSE",
            format_price(
                best_model["Cross Validation RMSE"]
            )
        )

    with col3:

        improvement = (
            (
                cv_data["Cross Validation RMSE"].max()
                - best_model["Cross Validation RMSE"]
            )
            / cv_data["Cross Validation RMSE"].max()
        ) * 100

        st.metric(
            "Improvement vs Highest CV RMSE",
            f"{improvement:.2f}%"
        )

    st.caption(
        "These RMSE values are historical five-fold cross-validation "
        "results recorded for the project."
    )

    st.divider()

    st.subheader("Cross-Validation RMSE Comparison")

    fig_cv = px.bar(
        cv_data.sort_values("Cross Validation RMSE"),
        x="Model",
        y="Cross Validation RMSE",
        color="Model",
        text_auto=".2s",
        title="Five-Fold Cross-Validation RMSE"
    )

    fig_cv.update_layout(
        template="plotly_white",
        showlegend=False,
        yaxis_title="Cross-Validation RMSE ($)"
    )

    st.plotly_chart(
        fig_cv,
        use_container_width=True
    )

    st.dataframe(
        cv_data.style.format({
            "Cross Validation RMSE": "${:,.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Selected Model Test-Set Evaluation")

    # Read test metrics from model_information.json.
    # Do not invent missing values.

    metric_keys = {
        "MAE": "test_mae",
        "RMSE": "test_rmse",
        "R² Score": "test_r2_score"
    }

    available_metrics = {}

    for label, key in metric_keys.items():

        value = model_info.get(key)

        if value is not None:

            try:

                value = float(value)

                if np.isfinite(value):
                    available_metrics[label] = value

            except (TypeError, ValueError):
                pass

    if available_metrics:

        metric_cols = st.columns(len(available_metrics))

        for index, (label, value) in enumerate(
            available_metrics.items()
        ):

            with metric_cols[index]:

                if label == "R² Score":

                    st.metric(
                        label,
                        f"{value:.4f}"
                    )

                else:

                    st.metric(
                        label,
                        format_price(value)
                    )

    else:

        st.info(
            "Test-set MAE, RMSE and R² values are not available "
            "in models/model_information.json. Add the actual "
            "notebook evaluation values there to display them."
        )

    st.divider()

    st.subheader("Understanding the Metrics")

    st.markdown("""
    **Mean Absolute Error (MAE)**

    Average absolute difference between actual and predicted prices.
    Lower MAE indicates smaller average prediction errors.

    **Root Mean Squared Error (RMSE)**

    Measures prediction errors while giving greater weight to
    larger errors. Lower RMSE indicates better performance.

    **R² Score**

    Indicates how much variation in property prices is explained
    by the model. A score closer to 1 indicates a stronger fit.

    **Cross-Validation RMSE**

    Measures model performance across validation folds during
    model selection and tuning.
    """)

    st.caption(
        "Cross-validation and test-set metrics are different "
        "evaluation results and should not be treated as interchangeable."
    )


# ============================================================
# 19. SHAP EXPLAINABILITY
# ============================================================

elif page == "SHAP Explainability":

    st.title("🔍 SHAP Explainability")

    st.write(
        "Understand how different property features influence "
        "the machine learning prediction."
    )

    if "last_valuation_data" not in st.session_state:

        st.info(
            "First generate a property valuation in the "
            "Property Valuation page."
        )

    else:

        property_data = st.session_state[
            "last_valuation_data"
        ]

        explanation = st.session_state.get(
            "last_valuation_explanation"
        )

        if explanation is None:

            explanation = get_shap_explanation(
                property_data
            )

        if explanation is not None and not explanation.empty:

            st.subheader("Top Feature Contributions")

            chart_data = explanation.copy()

            chart_data["Direction"] = np.where(
                chart_data["Impact"] >= 0,
                "Increases Prediction",
                "Decreases Prediction"
            )

            fig = px.bar(
                chart_data.sort_values("Impact"),
                x="Impact",
                y="Feature",
                color="Direction",
                orientation="h",
                title="SHAP Feature Impact"
            )

            fig.update_layout(
                template="plotly_white",
                xaxis_title="SHAP Value",
                yaxis_title="Feature"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Feature Contribution Table")

            st.dataframe(
                explanation[
                    ["Feature", "Impact", "Absolute Impact"]
                ],
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Positive SHAP values push the prediction higher; "
                "negative values push it lower relative to the "
                "model's baseline prediction."
            )

        else:

            st.warning(
                "SHAP explanation is unavailable for this prediction."
            )


# ============================================================
# 20. ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.write(
        "Real Estate Valuation System is a machine learning "
        "project that predicts residential property prices "
        "using property characteristics."
    )

    st.divider()

    st.subheader("Project Overview")

    st.markdown("""
    The project uses the Ames Housing dataset to build a
    machine learning-based property valuation system.

    Users can enter property details and receive an estimated
    property value through a trained Gradient Boosting model.

    The application also provides property comparison,
    location analytics, price analysis, PDF reports,
    prediction history and SHAP explainability.
    """)

    st.divider()

    st.subheader("Technology Stack")

    technologies = [
        "Python",
        "Pandas",
        "NumPy",
        "Scikit-learn",
        "Gradient Boosting",
        "LightGBM",
        "SHAP",
        "Streamlit",
        "Plotly",
        "ReportLab"
    ]

    st.write(" | ".join(technologies))

    st.divider()

    st.subheader("Machine Learning Workflow")

    workflow = [
        "Dataset collection",
        "Data preprocessing",
        "Exploratory data analysis",
        "Feature engineering",
        "Train-test splitting",
        "Model training",
        "Hyperparameter tuning",
        "Model evaluation",
        "Model selection",
        "SHAP explainability",
        "Deployment using Streamlit"
    ]

    for index, step in enumerate(workflow, start=1):

        st.write(f"**{index}.** {step}")

    st.divider()

    st.subheader("Dataset Information")

    if not df.empty:

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Rows",
                f"{df.shape[0]:,}"
            )

        with col2:

            st.metric(
                "Columns",
                f"{df.shape[1]:,}"
            )

    st.divider()

    st.subheader("Project Developer")

    st.write("**Sushant Tiwari**")

    st.write(
        "B.Tech — Computer Science and Engineering (AI/ML)"
    )

    st.write(
        "Dev Bhoomi Uttarakhand University"
    )

    st.divider()

    st.subheader("Project Limitations")

    st.warning("""
    - The model is trained using the Ames Housing dataset.
    - Predictions are expressed in USD.
    - The dataset represents historical property transactions.
    - The input form exposes selected features only.
    - Other model features retain values from the saved default input.
    - Prediction history is session-based.
    - Predictions are not professional property appraisals.
    - SHAP explains model behavior; it does not establish causation.
    """)


# ============================================================
# 21. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:10px;">
        <p>🏠 Real Estate Valuation System</p>
        <p>AI-Powered Property Price Prediction</p>
        <p>Built with Python, Machine Learning and Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)
