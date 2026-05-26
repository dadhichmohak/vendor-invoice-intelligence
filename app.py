import streamlit as st
import pandas as pd

from inference.predict_freight import (
    predict_freight_cost
)

from inference.predict_invoice_flag import (
    predict_invoice_flag
)


# =========================================================
# Page Configuration
# =========================================================

st.set_page_config(
    page_title="Vendor Invoice Intelligence Portal",
    page_icon="📦",
    layout="wide"
)


# =========================================================
# Header
# =========================================================

st.title(
    "📦 Vendor Invoice Intelligence Portal"
)

st.markdown("""
AI-powered platform for:

- 🚚 Freight Cost Prediction
- 🚨 Invoice Risk Detection
- 📊 Vendor Invoice Analytics
""")

st.divider()


# =========================================================
# Sidebar
# =========================================================

st.sidebar.title("Navigation")

selected_module = st.sidebar.radio(
    "Choose Module",
    [
        "Freight Cost Prediction",
        "Invoice Risk Prediction"
    ]
)


# =========================================================
# Freight Prediction
# =========================================================

if selected_module == "Freight Cost Prediction":

    st.header("🚚 Freight Cost Prediction")

    st.markdown("""
    Predict freight cost based on invoice value.
    """)

    with st.form("freight_prediction_form"):

        dollars = st.number_input(
            "Invoice Dollars",
            min_value=0.0,
            value=18500.0
        )

        submit_freight = st.form_submit_button(
            "Predict Freight"
        )

    if submit_freight:

        input_data = {
            "Dollars": [dollars]
        }

        prediction_df = predict_freight_cost(
            input_data
        )

        predicted_freight = prediction_df[
            "Predicted_Freight"
        ].iloc[0]

        st.success(
            "Prediction completed successfully."
        )

        st.metric(
            "Predicted Freight Cost",
            f"${predicted_freight:,.2f}"
        )

        st.dataframe(
            prediction_df,
            use_container_width=True
        )


# =========================================================
# Invoice Risk Prediction
# =========================================================

else:

    st.header("🚨 Invoice Risk Prediction")

    st.markdown("""
    Predict whether an invoice should be:
    
    - ✅ Auto Approved
    - 🚩 Flagged for Manual Review
    """)

    with st.form("invoice_risk_form"):

        col1, col2 = st.columns(2)

        with col1:

            invoice_quantity = st.number_input(
                "Invoice Quantity",
                min_value=1,
                value=120
            )

            invoice_dollars = st.number_input(
                "Invoice Dollars",
                min_value=0.0,
                value=18000.0
            )

            freight = st.number_input(
                "Freight",
                min_value=0.0,
                value=1200.0
            )

            total_brands = st.number_input(
                "Total Brands",
                min_value=1,
                value=4
            )

        with col2:

            total_item_quantity = st.number_input(
                "Total Item Quantity",
                min_value=1,
                value=110
            )

            days_po_to_invoice = st.number_input(
                "Days PO to Invoice",
                min_value=0,
                value=5
            )

            total_item_dollars = st.number_input(
                "Total Item Dollars",
                min_value=0.0,
                value=17950.0
            )

        submit_invoice = st.form_submit_button(
            "Predict Invoice Risk"
        )

    if submit_invoice:

        input_data = {

            "invoice_quantity": [
                invoice_quantity
            ],

            "invoice_dollars": [
                invoice_dollars
            ],

            "Freight": [
                freight
            ],

            "total_brands": [
                total_brands
            ],

            "total_item_quantity": [
                total_item_quantity
            ],

            "days_po_to_invoice": [
                days_po_to_invoice
            ],

            "total_item_dollars": [
                total_item_dollars
            ]
        }

        prediction_df = predict_invoice_flag(
            input_data
        )

        predicted_flag = prediction_df[
            "Predicted_Flag"
        ].iloc[0]

        risk_probability = prediction_df[
            "Risk_Probability"
        ].iloc[0]

        risk_status = prediction_df[
            "Risk_Status"
        ].iloc[0]

        if predicted_flag == 1:

            st.error(
                f"🚨 {risk_status}"
            )

        else:

            st.success(
                f"✅ {risk_status}"
            )

        st.metric(
            "Risk Probability",
            f"{risk_probability * 100:.2f}%"
        )

        st.dataframe(
            prediction_df,
            use_container_width=True
        )