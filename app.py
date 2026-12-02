
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Real Estate AVM",
    page_icon="🏠",
    layout="wide"
)

# ==================================================
# 2. PROFESSIONAL CSS DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

.main .block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1 {
    color: #16325c;
    font-weight: 800;
}

h2, h3 {
    color: #24476b;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e1e7ef;
    padding: 22px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

div[data-testid="stForm"] {
    background-color: white;
    padding: 24px;
    border-radius: 14px;
    border: 1px solid #e1e7ef;
}

.stFormSubmitButton button {
    background-color: #1d4ed8;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 12px 22px;
    font-weight: 600;
    width: 100%;
}

.stFormSubmitButton button:hover {
    background-color: #163a9c;
    color: white;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD SAVED MODEL
# ==================================================

@st.cache_resource
def load_model():

    model = joblib.load(
        "models/best_model.joblib"
    )

    default_input = joblib.load(
        "models/default_input.joblib"
    )

    explainer = shap.TreeExplainer(
        model.named_steps["model"]
    )

    return model, default_input, explainer


try:

    model, default_input, explainer = load_model()

except Exception as e:

    st.error(f"Unable to load model files: {e}")
    st.stop()


# ==================================================
# 4. DASHBOARD HEADER
# ==================================================

st.title("🏠 Real Estate Valuation System")

st.markdown("""
### AI-Powered Property Price Prediction

An intelligent property valuation application built using
Machine Learning and Explainable AI (SHAP).

Enter property details to estimate its market value and
understand which features influence the prediction.
""")

st.markdown("---")


# ==================================================
# 5. PROJECT OVERVIEW
# ==================================================

st.subheader("📌 Project Overview")

col1, col2, col3 = st.columns(3)

with col1:

    st.info(
        "🤖 Machine Learning\n\nGradient Boosting"
    )

with col2:

    st.info(
        "📊 Explainable AI\n\nSHAP Analysis"
    )

with col3:

    st.info(
        "🏠 Dataset\n\nAmes Housing"
    )

st.markdown("---")


# ==================================================
# 6. PROPERTY INFORMATION FORM
# ==================================================

st.header("🏡 Property Information")

st.write(
    "Enter the property details below to estimate its value."
)

with st.form("property_form"):

    col1, col2 = st.columns(2)

    with col1:

        gr_liv_area = st.number_input(
            "Living Area (square feet)",
            min_value=100,
            max_value=10000,
            value=1500
        )

        overall_qual = st.slider(
            "Overall Quality",
            min_value=1,
            max_value=10,
            value=5
        )

        year_built = st.number_input(
            "Year Built",
            min_value=1800,
            max_value=2010,
            value=2000
        )

        lot_area = st.number_input(
            "Lot Area",
            min_value=100,
            max_value=100000,
            value=8000
        )

    with col2:

        total_bsmt_sf = st.number_input(
            "Basement Area",
            min_value=0,
            max_value=10000,
            value=800
        )

        garage_area = st.number_input(
            "Garage Area",
            min_value=0,
            max_value=3000,
            value=400
        )

        full_bath = st.number_input(
            "Full Bathrooms",
            min_value=0,
            max_value=10,
            value=2
        )

        bedroom_abvgr = st.number_input(
            "Bedrooms Above Ground",
            min_value=0,
            max_value=15,
            value=3
        )

    st.subheader("📍 Location Information")

    if "Neighborhood" in default_input.columns:

        neighborhoods = sorted(
            default_input["Neighborhood"]
            .dropna()
            .unique()
            .tolist()
        )

        selected_neighborhood = st.selectbox(
            "Select Neighborhood",
            neighborhoods
        )

    else:

        selected_neighborhood = None

    submitted = st.form_submit_button(
        "💰 Estimate Property Price"
    )


# ==================================================
# 7. PREDICTION AND EXPLAINABILITY
# ==================================================

if submitted:

    property_data = default_input.copy()

    updates = {
        "GrLivArea": gr_liv_area,
        "OverallQual": overall_qual,
        "YearBuilt": year_built,
        "LotArea": lot_area,
        "TotalBsmtSF": total_bsmt_sf,
        "GarageArea": garage_area,
        "FullBath": full_bath,
        "BedroomAbvGr": bedroom_abvgr
    }

    for column, value in updates.items():

        if column in property_data.columns:

            property_data.loc[:, column] = value

    if selected_neighborhood is not None:

        property_data.loc[:, "Neighborhood"] = (
            selected_neighborhood
        )

    # Update engineered features

    if "TotalArea" in property_data.columns:

        property_data.loc[:, "TotalArea"] = (
            gr_liv_area + total_bsmt_sf
        )

    if "HouseAge" in property_data.columns:

        sale_year = int(
            property_data["YrSold"].iloc[0]
        )

        property_data.loc[:, "HouseAge"] = max(
            0,
            sale_year - year_built
        )

    if "YearsSinceRemodel" in property_data.columns:

        remodel_year = int(
            property_data["YearRemodAdd"].iloc[0]
        )

        sale_year = int(
            property_data["YrSold"].iloc[0]
        )

        property_data.loc[:, "YearsSinceRemodel"] = max(
            0,
            sale_year - remodel_year
        )

    try:

        # ------------------------------------------
        # 8. GENERATE PRICE PREDICTION
        # ------------------------------------------

        prediction = model.predict(
            property_data
        )[0]

        st.markdown("---")

        st.header("💰 Property Valuation Result")

        st.success(
            "Property valuation generated successfully!"
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                label="Estimated Property Price",
                value=f"${prediction:,.2f}"
            )

        with result_col2:

            st.metric(
                label="Prediction Model",
                value="Gradient Boosting"
            )

        st.caption(
            "Currency: USD. This is a machine learning "
            "estimate, not a certified property appraisal."
        )

        st.markdown("---")


        # ------------------------------------------
        # 9. SHAP EXPLANATION
        # ------------------------------------------

        st.header("📊 Explainable AI - SHAP Analysis")

        st.write(
            "Understand how individual property features "
            "influence the predicted property price."
        )

        processed_property = (
            model.named_steps["preprocessor"]
            .transform(property_data)
        )

        if hasattr(processed_property, "toarray"):

            processed_property = (
                processed_property.toarray()
            )

        property_shap_values = explainer(
            processed_property
        )

        feature_names = (
            model.named_steps["preprocessor"]
            .get_feature_names_out()
        )


        # ------------------------------------------
        # 10. SHAP WATERFALL PLOT
        # ------------------------------------------

        st.subheader("Individual Property Explanation")

        st.write(
            "The waterfall plot shows which features "
            "increase or decrease the predicted price."
        )

        shap.plots.waterfall(
            property_shap_values[0],
            max_display=15,
            show=False
        )

        fig = plt.gcf()

        st.pyplot(
            fig,
            clear_figure=True
        )

        plt.close(fig)


        # ------------------------------------------
        # 11. FEATURE CONTRIBUTIONS
        # ------------------------------------------

        st.subheader("Feature Contributions")

        shap_contributions = (
            property_shap_values.values[0]
        )

        contribution_df = pd.DataFrame({

            "Feature": feature_names,

            "SHAP Value": shap_contributions

        })

        contribution_df["Absolute Impact"] = (
            contribution_df["SHAP Value"].abs()
        )

        contribution_df = (
            contribution_df
            .sort_values(
                by="Absolute Impact",
                ascending=False
            )
            .head(10)
        )

        contribution_df = (
            contribution_df.sort_values(
                by="SHAP Value"
            )
        )

        st.bar_chart(
            contribution_df.set_index("Feature")[
                "SHAP Value"
            ]
        )

        st.caption(
            "Positive SHAP values push the prediction higher; "
            "negative values push it lower relative to the "
            "model's baseline."
        )

        st.markdown("---")


        # ------------------------------------------
        # 12. ENTERED PROPERTY DETAILS
        # ------------------------------------------

        st.subheader("🏡 Entered Property Details")

        display_details = pd.DataFrame({

            "Property Feature": [

                "Living Area",
                "Overall Quality",
                "Year Built",
                "Lot Area",
                "Basement Area",
                "Garage Area",
                "Full Bathrooms",
                "Bedrooms Above Ground"

            ],

            "Value": [

                gr_liv_area,
                overall_qual,
                year_built,
                lot_area,
                total_bsmt_sf,
                garage_area,
                full_bath,
                bedroom_abvgr

            ]

        })

        st.dataframe(
            display_details,
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:

        st.error(
            f"Prediction or SHAP explanation failed: {e}"
        )


# ==================================================
# 13. FOOTER
# ==================================================

st.markdown("---")

st.caption(
    "Real Estate AVM | Machine Learning | "
    "Gradient Boosting | SHAP Explainability"
)

st.caption(
    "Disclaimer: Predictions are estimates based on "
    "the trained Ames Housing dataset and are not "
    "professional property appraisals."
)
