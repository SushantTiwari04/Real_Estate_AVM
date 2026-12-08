
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from io import BytesIO
from datetime import datetime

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


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Real Estate Valuation System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# PATHS AND MODEL LOADING
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
DEFAULT_INPUT_PATH = BASE_DIR / "models" / "default_input.joblib"
DATA_PATH = BASE_DIR / "ames_housing.csv"


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    default_input = joblib.load(DEFAULT_INPUT_PATH)
    return model, default_input


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None

    return pd.read_csv(DATA_PATH)


try:
    model, default_input = load_model()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.stop()


df = load_dataset()


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F5F7FB;
}

section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E5E7EB;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #17365D;
}

.subtitle {
    color: #64748B;
    font-size: 15px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E5E7EB;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03);
}

.metric-label {
    color: #64748B;
    font-size: 14px;
}

.metric-value {
    color: #17365D;
    font-size: 27px;
    font-weight: 750;
}

.section-title {
    color: #17365D;
    font-weight: 700;
    font-size: 23px;
    margin-top: 15px;
}

div.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def money(value):
    return f"${value:,.2f}"


def get_neighborhoods():
    if df is None or "Neighborhood" not in df.columns:
        return []

    return sorted(df["Neighborhood"].dropna().unique().tolist())


def build_property_data(values):
    property_data = default_input.copy()

    if isinstance(property_data, pd.Series):
        property_data = property_data.to_frame().T

    property_data = property_data.reset_index(drop=True)

    for key, value in values.items():
        if key in property_data.columns:
            property_data.loc[0, key] = value

    return property_data


def render_property_inputs(key_prefix):
    st.subheader("Property Details")

    values = {}

    col1, col2 = st.columns(2)

    with col1:
        values["OverallQual"] = st.slider(
            "Overall Quality",
            1, 10, 5,
            key=f"{key_prefix}_quality"
        )

        values["GrLivArea"] = st.number_input(
            "Living Area (sq ft)",
            min_value=300,
            max_value=6000,
            value=1500,
            step=50,
            key=f"{key_prefix}_area"
        )

        values["GarageCars"] = st.selectbox(
            "Garage Capacity",
            [0, 1, 2, 3, 4],
            index=2,
            key=f"{key_prefix}_garage"
        )

        values["TotalBsmtSF"] = st.number_input(
            "Basement Area (sq ft)",
            min_value=0,
            max_value=3000,
            value=800,
            step=50,
            key=f"{key_prefix}_basement"
        )

    with col2:
        values["YearBuilt"] = st.number_input(
            "Year Built",
            min_value=1870,
            max_value=2026,
            value=2000,
            key=f"{key_prefix}_year"
        )

        values["FullBath"] = st.selectbox(
            "Full Bathrooms",
            [0, 1, 2, 3, 4],
            index=2,
            key=f"{key_prefix}_bath"
        )

        values["BedroomAbvGr"] = st.selectbox(
            "Bedrooms",
            [1, 2, 3, 4, 5, 6],
            index=2,
            key=f"{key_prefix}_bedrooms"
        )

        values["LotArea"] = st.number_input(
            "Lot Area (sq ft)",
            min_value=1000,
            max_value=50000,
            value=8000,
            step=500,
            key=f"{key_prefix}_lot"
        )

    if "Neighborhood" in default_input.columns:
        neighborhoods = get_neighborhoods()

        if neighborhoods:
            values["Neighborhood"] = st.selectbox(
                "Neighborhood",
                neighborhoods,
                key=f"{key_prefix}_neighborhood"
            )

    return values


def predict_property(values):
    property_data = build_property_data(values)
    prediction = float(model.predict(property_data)[0])

    return property_data, prediction


def create_valuation_pdf(
    property_details,
    predicted_price,
    shap_details=None
):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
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
        fontSize=21,
        textColor=colors.HexColor("#17365D"),
        alignment=TA_CENTER,
        spaceAfter=12
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=8
    )

    story = []

    story.append(
        Paragraph("REAL ESTATE VALUATION REPORT", title_style)
    )

    story.append(
        Paragraph(
            "AI-Powered Property Price Estimation",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph("Valuation Summary", heading_style)
    )

    summary_data = [
        ["Estimated Property Price", money(predicted_price)],
        [
            "Report Generated",
            datetime.now().strftime("%d %B %Y, %I:%M %p")
        ],
        ["Prediction Model", "Gradient Boosting Regressor"]
    ]

    summary_table = Table(
        summary_data,
        colWidths=[230, 230]
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8F0FA")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#17365D")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 9)
    ]))

    story.append(summary_table)

    story.append(
        Paragraph("Property Details", heading_style)
    )

    property_data = [["Feature", "Value"]]

    for key, value in property_details.items():
        property_data.append([str(key), str(value)])

    property_table = Table(
        property_data,
        colWidths=[230, 230],
        repeatRows=1
    )

    property_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(property_table)

    if shap_details:
        story.append(
            Paragraph("Key Model Contributions", heading_style)
        )

        shap_data = [["Feature", "Contribution"]]

        for feature, contribution in shap_details:
            shap_data.append([
                str(feature),
                f"{contribution:+.2f}"
            ])

        shap_table = Table(
            shap_data,
            colWidths=[230, 230]
        )

        shap_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7)
        ]))

        story.append(shap_table)

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Disclaimer: This estimate is generated using a machine-learning "
            "model trained on the Ames Housing dataset. It is an educational "
            "estimate, not a certified appraisal or a live market valuation.",
            styles["Italic"]
        )
    )

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()



def get_shap_explanation(property_data):
    try:
        # Get preprocessing and model steps
        preprocessor = model.named_steps["preprocessor"]
        trained_model = model.named_steps["model"]

        # Transform property data
        transformed_data = preprocessor.transform(property_data)

        # Convert transformed data into numeric array
        if hasattr(transformed_data, "toarray"):
            transformed_data = transformed_data.toarray()

        transformed_data = np.asarray(
            transformed_data,
            dtype=np.float64
        )

        # Create SHAP explainer
        explainer = shap.TreeExplainer(trained_model)

        # Calculate SHAP values
        shap_values = explainer.shap_values(
            transformed_data
        )

        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        shap_values = np.asarray(
            shap_values,
            dtype=np.float64
        )

        if shap_values.ndim == 3:
            shap_values = shap_values[0]

        shap_values = shap_values.reshape(-1)

        # Get feature names after preprocessing
        try:
            feature_names = preprocessor.get_feature_names_out()
        except Exception:
            feature_names = [
                f"Feature {i + 1}"
                for i in range(len(shap_values))
            ]

        feature_names = list(feature_names)

        # Match feature names with SHAP values
        if len(feature_names) != len(shap_values):
            feature_names = [
                f"Feature {i + 1}"
                for i in range(len(shap_values))
            ]

        explanation = sorted(
            zip(feature_names, shap_values),
            key=lambda x: abs(x[1]),
            reverse=True
        )

        return explainer, transformed_data, explanation

    except Exception as e:
        st.warning(
            f"SHAP explanation could not be generated: {e}"
        )
        return None, None, []

    try:
        explainer = shap.TreeExplainer(
            model.named_steps["model"]
        )

        transformed_data = model.named_steps["preprocessor"].transform(
            property_data
        )

        shap_values = explainer.shap_values(transformed_data)

        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        values = np.array(shap_values).reshape(-1)

        feature_names = default_input.columns.tolist()

        if len(feature_names) != len(values):
            feature_names = [
                f"Feature {i + 1}"
                for i in range(len(values))
            ]

        explanation = sorted(
            zip(feature_names, values),
            key=lambda x: abs(x[1]),
            reverse=True
        )

        return explainer, transformed_data, explanation

    except Exception as e:
        st.warning(f"SHAP explanation could not be generated: {e}")
        return None, None, []


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🏠 Real Estate AVM")

st.sidebar.caption(
    "AI-Powered Property Valuation System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview Dashboard",
        "Property Valuation",
        "Property Comparison",
        "Location Analytics",
        "Model Performance",
        "SHAP Explainability",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning based property price estimation "
    "using the Ames Housing dataset."
)


# --------------------------------------------------
# PAGE 1: OVERVIEW DASHBOARD
# --------------------------------------------------

if page == "Overview Dashboard":

    st.markdown(
        '<div class="main-title">Real Estate Valuation System</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered property price prediction and analytics</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown("### Dashboard Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Machine Learning Model</div>
            <div class="metric-value">Gradient Boosting</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Dataset</div>
            <div class="metric-value">Ames Housing</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Explainability</div>
            <div class="metric-value">SHAP</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.markdown("### Available Features")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        **🏠 Property Valuation**

        Estimate property prices using machine learning.

        **📊 Property Comparison**

        Compare two or three property predictions.

        **📍 Location Analytics**

        Explore average property prices by neighborhood.
        """)

    with c2:
        st.markdown("""
        **📈 Model Performance**

        Explore model evaluation information.

        **🔍 SHAP Explainability**

        Understand which property features influence predictions.

        **📄 PDF Report**

        Generate downloadable property valuation reports.
        """)

    if df is not None:
        st.markdown("### Dataset Information")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Total Properties", f"{len(df):,}")

        with col2:
            if "Neighborhood" in df.columns:
                st.metric(
                    "Neighborhoods",
                    df["Neighborhood"].nunique()
                )


# --------------------------------------------------
# PAGE 2: PROPERTY VALUATION
# --------------------------------------------------

elif page == "Property Valuation":

    st.title("🏠 Property Valuation")

    st.write(
        "Enter property details to estimate its market price."
    )

    with st.form("valuation_form"):

        values = render_property_inputs("valuation")

        submitted = st.form_submit_button(
            "Predict Property Price",
            use_container_width=True
        )

    if submitted:

        property_data, prediction = predict_property(values)

        st.session_state["last_prediction"] = prediction
        st.session_state["last_property_data"] = property_data

        st.divider()

        st.subheader("Estimated Property Value")

        st.success(
            f"Estimated Price: {money(prediction)}"
        )

        st.metric(
            "Predicted Property Price",
            money(prediction)
        )

        st.markdown("### SHAP Explainability")

        explainer, transformed_data, shap_details = (
            get_shap_explanation(property_data)
        )

        if shap_details:

            top_features = shap_details[:10]

            shap_df = pd.DataFrame(
                top_features,
                columns=["Feature", "SHAP Contribution"]
            )

            st.bar_chart(
                shap_df.set_index("Feature")
            )

            st.markdown("#### Top Feature Contributions")

            st.dataframe(
                shap_df,
                use_container_width=True,
                hide_index=True
            )

            try:
                explanation_values = np.array(
                    explainer.shap_values(transformed_data)
                )

                if explanation_values.ndim == 3:
                    explanation_values = explanation_values[0]

                if explanation_values.ndim == 2:
                    explanation_values = explanation_values[0]

                feature_names = list(
                    model.named_steps["preprocessor"].get_feature_names_out()
                )

                if len(feature_names) == len(explanation_values):
                    explanation = shap.Explanation(
                        values=explanation_values,
                        base_values=explainer.expected_value,
                        data=np.array(transformed_data)[0],
                        feature_names=feature_names
                    )

                    fig, ax = plt.subplots(figsize=(10, 6))

                    shap.plots.waterfall(
                        explanation,
                        max_display=10,
                        show=False
                    )

                    st.pyplot(plt.gcf())
                    plt.close()

            except Exception as e:
                st.info(
                    f"Waterfall chart unavailable: {e}"
                )

        st.divider()

        st.subheader("📄 Download Valuation Report")

        pdf_details = {
            key: value
            for key, value in values.items()
        }

        pdf_details.update({
            "Estimated Price": money(prediction)
        })

        pdf_bytes = create_valuation_pdf(
            pdf_details,
            prediction,
            shap_details[:10] if shap_details else None
        )

        st.download_button(
            label="⬇️ Download PDF Valuation Report",
            data=pdf_bytes,
            file_name="property_valuation_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )


# --------------------------------------------------
# PAGE 3: PROPERTY COMPARISON
# --------------------------------------------------

elif page == "Property Comparison":

    st.title("⚖️ Property Comparison")

    st.write(
        "Compare estimated prices of two or three properties."
    )

    number_of_properties = st.radio(
        "Number of properties",
        [2, 3],
        horizontal=True
    )

    with st.form("comparison_form"):

        property_values = []

        for i in range(number_of_properties):

            st.markdown(f"### Property {i + 1}")

            values = render_property_inputs(
                f"comparison_{i}"
            )

            property_values.append(values)

            if i < number_of_properties - 1:
                st.divider()

        compare = st.form_submit_button(
            "Compare Properties",
            use_container_width=True
        )

    if compare:

        results = []

        for i, values in enumerate(property_values):

            _, prediction = predict_property(values)

            results.append({
                "Property": f"Property {i + 1}",
                "Estimated Price": prediction,
                **values
            })

        results_df = pd.DataFrame(results)

        st.divider()

        st.subheader("Comparison Results")

        columns = st.columns(number_of_properties)

        for i, result in enumerate(results):

            with columns[i]:
                st.metric(
                    result["Property"],
                    money(result["Estimated Price"])
                )

        st.markdown("### Price Comparison Chart")

        chart_df = pd.DataFrame({
            "Property": [
                r["Property"] for r in results
            ],
            "Estimated Price": [
                r["Estimated Price"] for r in results
            ]
        })

        st.bar_chart(
            chart_df.set_index("Property")
        )

        st.markdown("### Property Details")

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        highest = max(
            results,
            key=lambda x: x["Estimated Price"]
        )

        lowest = min(
            results,
            key=lambda x: x["Estimated Price"]
        )

        st.success(
            f"{highest['Property']} has the highest estimated value: "
            f"{money(highest['Estimated Price'])}"
        )

        st.info(
            f"Price difference: "
            f"{money(highest['Estimated Price'] - lowest['Estimated Price'])}"
        )


# --------------------------------------------------
# PAGE 4: LOCATION ANALYTICS
# --------------------------------------------------

elif page == "Location Analytics":

    st.title("📍 Location Analytics")

    st.write(
        "Explore property prices across different neighborhoods."
    )

    if df is None:

        st.error(
            "Dataset not found. Please place ames_housing.csv "
            "in your project folder."
        )

    elif "Neighborhood" not in df.columns or "SalePrice" not in df.columns:

        st.error(
            "Dataset must contain Neighborhood and SalePrice columns."
        )

    else:

        neighborhood_stats = (
            df.groupby("Neighborhood")["SalePrice"]
            .agg(
                Property_Count="count",
                Average_Price="mean",
                Median_Price="median",
                Minimum_Price="min",
                Maximum_Price="max"
            )
            .reset_index()
            .sort_values(
                "Average_Price",
                ascending=False
            )
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total Neighborhoods",
                len(neighborhood_stats)
            )

        with col2:
            st.metric(
                "Total Properties",
                f"{len(df):,}"
            )

        with col3:
            st.metric(
                "Overall Average Price",
                money(df["SalePrice"].mean())
            )

        st.divider()

        st.markdown("### Average Price by Neighborhood")

        chart_data = neighborhood_stats[
            ["Neighborhood", "Average_Price"]
        ].set_index("Neighborhood")

        st.bar_chart(chart_data)

        st.markdown("### Property Count by Neighborhood")

        count_data = neighborhood_stats[
            ["Neighborhood", "Property_Count"]
        ].set_index("Neighborhood")

        st.bar_chart(count_data)

        st.divider()

        st.markdown("### Explore Individual Neighborhood")

        selected_neighborhood = st.selectbox(
            "Select Neighborhood",
            neighborhood_stats["Neighborhood"].tolist()
        )

        selected_data = neighborhood_stats[
            neighborhood_stats["Neighborhood"]
            == selected_neighborhood
        ].iloc[0]

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Average Price",
                money(selected_data["Average_Price"])
            )

        with c2:
            st.metric(
                "Median Price",
                money(selected_data["Median_Price"])
            )

        with c3:
            st.metric(
                "Property Count",
                int(selected_data["Property_Count"])
            )

        st.divider()

        st.markdown("### Neighborhood Price Analysis")

        st.dataframe(
            neighborhood_stats.style.format({
                "Average_Price": "${:,.2f}",
                "Median_Price": "${:,.2f}",
                "Minimum_Price": "${:,.2f}",
                "Maximum_Price": "${:,.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# PAGE 5: MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("📈 Model Performance")

    st.write(
        "The project uses Gradient Boosting as its selected prediction model."
    )

    st.markdown("### Model Comparison")

    performance_data = pd.DataFrame({
        "Model": [
            "Gradient Boosting",
            "LightGBM",
            "Random Forest"
        ],
        "Cross Validation RMSE": [
            26452.69,
            28446.20,
            29605.79
        ]
    })

    st.dataframe(
        performance_data,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### RMSE Comparison")

    st.bar_chart(
        performance_data.set_index("Model")
    )

    st.success(
        "Gradient Boosting achieved the lowest RMSE "
        "among the compared models."
    )

    st.info(
        "RMSE represents the typical scale of prediction error. "
        "A lower RMSE indicates better predictive performance "
        "on the evaluation data."
    )


# --------------------------------------------------
# PAGE 6: SHAP EXPLAINABILITY
# --------------------------------------------------

elif page == "SHAP Explainability":

    st.title("🔍 SHAP Explainability")

    st.write(
        "SHAP helps explain how different property features "
        "influence machine-learning predictions."
    )

    st.markdown("### How SHAP Works")

    st.markdown("""
    - SHAP means SHapley Additive exPlanations.
    - It explains individual model predictions.
    - Positive contributions increase the prediction.
    - Negative contributions decrease the prediction.
    - It helps make machine-learning predictions easier to understand.
    """)

    st.markdown("### SHAP in This Project")

    st.info(
        "The Property Valuation page displays feature contributions "
        "for the selected property when the model and preprocessing "
        "pipeline support SHAP TreeExplainer."
    )


# --------------------------------------------------
# PAGE 7: ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.title("ℹ️ About Project")

    st.markdown("""
    ## Real Estate Valuation System

    This project uses machine learning to estimate residential
    property prices using the Ames Housing dataset.

    ### Technology Stack

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Gradient Boosting
    - SHAP
    - Streamlit
    - Matplotlib
    - ReportLab

    ### Main Features

    1. Property price prediction
    2. Property comparison
    3. Neighborhood price analytics
    4. Model performance comparison
    5. SHAP explainability
    6. Downloadable PDF valuation report

    ### Dataset

    Ames Housing dataset.

    ### Project Purpose

    To demonstrate how machine learning can support
    property price estimation and data-driven analysis.

    ### Disclaimer

    This is an educational machine-learning project.
    Its predictions are not certified property appraisals
    or live market valuations.
    """)
