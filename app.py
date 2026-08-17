import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "fraud_model.pkl"
TIME_SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
AMOUNT_SCALER_PATH = BASE_DIR / "models" / "amount_scaler.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "threshold_config.json"

LEGIT_DEMO_PATH = (
    BASE_DIR / "data" / "demo" / "legitimate_example.csv"
)

FRAUD_DEMO_PATH = (
    BASE_DIR / "data" / "demo" / "fraud_example.csv"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_artifacts():

    model = joblib.load(MODEL_PATH)

    time_scaler = joblib.load(
        TIME_SCALER_PATH
    )

    amount_scaler = joblib.load(
        AMOUNT_SCALER_PATH
    )

    with open(THRESHOLD_PATH, "r") as f:
        config = json.load(f)

    threshold = config["threshold"]

    return (
        model,
        time_scaler,
        amount_scaler,
        threshold
    )


try:

    (
        model,
        time_scaler,
        amount_scaler,
        threshold
    ) = load_artifacts()

except Exception as e:

    st.error(
        f"Unable to load model files: {e}"
    )

    st.stop()


# ============================================================
# FEATURES
# ============================================================

PCA_FEATURES = [
    f"V{i}"
    for i in range(1, 29)
]

MODEL_FEATURES = (
    PCA_FEATURES
    + [
        "scaled_amount",
        "scaled_time"
    ]
)

REQUIRED_COLUMNS = [
    "Time",
    "Amount"
] + PCA_FEATURES


# ============================================================
# SIMPLE CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 38px;
        font-weight: 700;
        margin-bottom: 0px;
    }

    .subtitle {
        font-size: 17px;
        margin-bottom: 25px;
    }

    .risk-high {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-size: 26px;
        font-weight: bold;
        border: 2px solid #ff4b4b;
    }

    .risk-safe {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-size: 26px;
        font-weight: bold;
        border: 2px solid #21c354;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🛡️ FraudGuard AI")

    st.caption(
        "Machine Learning Fraud Detection"
    )

    st.divider()

    st.markdown("### Model Status")

    st.success("● Model Online")

    st.markdown(
        f"**Model:** XGBoost"
    )

    st.markdown(
        f"**Threshold:** {threshold:.4f}"
    )

    st.divider()

    st.markdown("### Model Performance")

    st.metric(
        "ROC-AUC",
        "0.9642"
    )

    st.metric(
        "PR-AUC",
        "0.8082"
    )

    st.metric(
        "F1-Score",
        "0.8402"
    )

    st.metric(
        "Precision",
        "95.95%"
    )

    st.divider()

    st.caption(
        "End-to-End ML Fraud Detection Project"
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🛡️ Fraud Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered credit card transaction risk assessment'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# TOP METRICS
# ============================================================

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "ROC-AUC",
        "0.9642"
    )

with col2:

    st.metric(
        "PR-AUC",
        "0.8082"
    )

with col3:

    st.metric(
        "F1-Score",
        "0.8402"
    )

with col4:

    st.metric(
        "Precision",
        "95.95%"
    )


st.divider()


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3 = st.tabs(
    [
        "🔍 Transaction Analyzer",
        "📁 Batch Analysis",
        "ℹ️ Model Information"
    ]
)


# ============================================================
# TRANSACTION ANALYZER
# ============================================================

with tab1:

    st.subheader(
        "Transaction Risk Analysis"
    )

    st.write(
        "Enter transaction information or load one of the "
        "provided dataset examples."
    )


    # --------------------------------------------------------
    # DEMO BUTTONS
    # --------------------------------------------------------

    st.markdown("### 🧪 Quick Demo")

    demo_col1, demo_col2 = st.columns(2)


    with demo_col1:

        if st.button(
            "✅ Load Legitimate Example",
            use_container_width=True
        ):

            if LEGIT_DEMO_PATH.exists():

                demo = pd.read_csv(
                    LEGIT_DEMO_PATH
                ).iloc[0]

                st.session_state["demo_data"] = (
                    demo.to_dict()
                )

                st.session_state["demo_type"] = (
                    "legitimate"
                )

                st.rerun()

            else:

                st.error(
                    "Legitimate demo file not found."
                )


    with demo_col2:

        if st.button(
            "🚨 Load Fraud Example",
            use_container_width=True
        ):

            if FRAUD_DEMO_PATH.exists():

                demo = pd.read_csv(
                    FRAUD_DEMO_PATH
                ).iloc[0]

                st.session_state["demo_data"] = (
                    demo.to_dict()
                )

                st.session_state["demo_type"] = (
                    "fraud"
                )

                st.rerun()

            else:

                st.error(
                    "Fraud demo file not found."
                )


    # --------------------------------------------------------
    # GET DEMO DATA
    # --------------------------------------------------------

    demo_data = st.session_state.get(
        "demo_data",
        {}
    )

    demo_type = st.session_state.get(
        "demo_type",
        ""
    )


    if demo_type == "legitimate":

        st.info(
            "A known legitimate transaction from the "
            "dataset has been loaded."
        )

    elif demo_type == "fraud":

        st.warning(
            "A known fraudulent transaction from the "
            "dataset has been loaded."
        )


    # --------------------------------------------------------
    # BASIC INPUTS
    # --------------------------------------------------------

    st.markdown("### Transaction Details")

    col1, col2 = st.columns(2)


    with col1:

        default_time = float(
            demo_data.get(
                "Time",
                10000.0
            )
        )

        time_value = st.number_input(
            "Transaction Time",
            min_value=0.0,
            value=default_time,
            step=1.0
        )


    with col2:

        default_amount = float(
            demo_data.get(
                "Amount",
                100.0
            )
        )

        amount_value = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=default_amount,
            step=1.0
        )


    # --------------------------------------------------------
    # PCA FEATURES
    # --------------------------------------------------------

    with st.expander(
        "⚙️ Advanced Features — V1 to V28",
        expanded=False
    ):

        pca_values = {}

        cols = st.columns(4)

        for i, feature in enumerate(PCA_FEATURES):

            default_value = float(
                demo_data.get(
                    feature,
                    0.0
                )
            )

            with cols[i % 4]:

                pca_values[feature] = st.number_input(
                    feature,
                    value=default_value,
                    format="%.6f",
                    key=f"pca_{feature}"
                )


    st.divider()


    # --------------------------------------------------------
    # ANALYZE BUTTON
    # --------------------------------------------------------

    if st.button(
        "🔍 ANALYZE TRANSACTION",
        type="primary",
        use_container_width=True
    ):

        # ----------------------------------------------------
        # CREATE INPUT DATA
        # ----------------------------------------------------

        input_data = {
            "Time": time_value,
            "Amount": amount_value
        }

        input_data.update(
            pca_values
        )

        input_df = pd.DataFrame(
            [input_data]
        )


        # ----------------------------------------------------
        # SCALE AMOUNT
        # ----------------------------------------------------

        scaled_amount = amount_scaler.transform(
            input_df[["Amount"]]
        )[0][0]


        # ----------------------------------------------------
        # SCALE TIME
        # ----------------------------------------------------

        scaled_time = time_scaler.transform(
            input_df[["Time"]]
        )[0][0]


        # ----------------------------------------------------
        # MODEL INPUT
        # ----------------------------------------------------

        model_input = pd.DataFrame(
            [
                [
                    *[
                        input_df.loc[
                            0,
                            feature
                        ]
                        for feature in PCA_FEATURES
                    ],
                    scaled_amount,
                    scaled_time
                ]
            ],
            columns=MODEL_FEATURES
        )


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        probability = model.predict_proba(
            model_input
        )[0][1]

        probability_percentage = (
            probability * 100
        )

        prediction = int(
            probability >= threshold
        )


        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        st.markdown(
            "## Risk Assessment"
        )

        result_col1, result_col2 = st.columns(2)


        with result_col1:

            st.metric(
                "Fraud Probability",
                f"{probability_percentage:.2f}%"
            )


        with result_col2:

            st.metric(
                "Decision Threshold",
                f"{threshold * 100:.2f}%"
            )


        # ----------------------------------------------------
        # HIGH RISK
        # ----------------------------------------------------

        if prediction == 1:

            st.markdown(
                f"""
                <div class="risk-high">
                🚨 HIGH RISK — FRAUD DETECTED
                </div>
                """,
                unsafe_allow_html=True
            )

            st.warning(
                "The predicted fraud probability is above "
                "the configured decision threshold."
            )


        # ----------------------------------------------------
        # SAFE
        # ----------------------------------------------------

        else:

            st.markdown(
                f"""
                <div class="risk-safe">
                ✅ SAFE — LEGITIMATE TRANSACTION
                </div>
                """,
                unsafe_allow_html=True
            )

            st.success(
                "The predicted fraud probability is below "
                "the configured decision threshold."
            )


        # ----------------------------------------------------
        # DEMO VERIFICATION
        # ----------------------------------------------------

        if demo_type == "fraud":

            st.caption(
                "Demo label: Fraudulent transaction from "
                "the original labeled dataset."
            )

        elif demo_type == "legitimate":

            st.caption(
                "Demo label: Legitimate transaction from "
                "the original labeled dataset."
            )


# ============================================================
# BATCH ANALYSIS
# ============================================================

with tab2:

    st.subheader(
        "📁 Batch Transaction Analysis"
    )

    st.write(
        "Upload a CSV containing Time, Amount and V1-V28 "
        "features."
    )


    uploaded_file = st.file_uploader(
        "Choose CSV file",
        type=["csv"]
    )


    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(
                uploaded_file
            )

        except Exception as e:

            st.error(
                f"Could not read CSV: {e}"
            )

            st.stop()


        # ----------------------------------------------------
        # VALIDATE
        # ----------------------------------------------------

        missing_columns = [
            column
            for column in REQUIRED_COLUMNS
            if column not in batch_df.columns
        ]


        if missing_columns:

            st.error(
                "The CSV is missing these columns:"
            )

            st.write(
                missing_columns
            )

            st.stop()


        st.success(
            "CSV validated successfully!"
        )


        st.write(
            f"**Transactions:** {len(batch_df):,}"
        )


        # ----------------------------------------------------
        # PREPROCESS
        # ----------------------------------------------------

        batch_processed = batch_df.copy()


        batch_processed[
            "scaled_amount"
        ] = amount_scaler.transform(
            batch_processed[["Amount"]]
        )


        batch_processed[
            "scaled_time"
        ] = time_scaler.transform(
            batch_processed[["Time"]]
        )


        model_batch = batch_processed[
            MODEL_FEATURES
        ].copy()


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        batch_probabilities = (
            model.predict_proba(
                model_batch
            )[:, 1]
        )


        # ----------------------------------------------------
        # RESULTS
        # ----------------------------------------------------

        results_df = batch_df.copy()


        results_df[
            "Fraud_Probability"
        ] = (
            batch_probabilities * 100
        ).round(2)


        results_df[
            "Prediction"
        ] = np.where(
            batch_probabilities >= threshold,
            "🚨 FRAUD",
            "✅ LEGITIMATE"
        )


        results_df[
            "Risk_Level"
        ] = np.where(
            batch_probabilities >= threshold,
            "HIGH",
            "LOW"
        )


        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        fraud_count = int(
            (
                batch_probabilities >= threshold
            ).sum()
        )

        legitimate_count = (
            len(results_df)
            - fraud_count
        )


        col1, col2, col3 = st.columns(3)


        with col1:

            st.metric(
                "Total Transactions",
                len(results_df)
            )


        with col2:

            st.metric(
                "🚨 Fraud",
                fraud_count
            )


        with col3:

            st.metric(
                "✅ Legitimate",
                legitimate_count
            )


        # ----------------------------------------------------
        # RESULTS
        # ----------------------------------------------------

        st.markdown(
            "### Prediction Results"
        )

        st.dataframe(
            results_df,
            use_container_width=True
        )


        # ----------------------------------------------------
        # DOWNLOAD
        # ----------------------------------------------------

        csv_output = results_df.to_csv(
            index=False
        ).encode("utf-8")


        st.download_button(
            "⬇️ Download Results CSV",
            data=csv_output,
            file_name="fraud_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )


# ============================================================
# MODEL INFORMATION
# ============================================================

with tab3:

    st.subheader(
        "ℹ️ About the Model"
    )

    st.markdown(
        """
        ### Fraud Detection ML Pipeline

        This application is the deployment layer of an
        end-to-end machine learning project.

        **Model**

        Tuned XGBoost Classifier

        **Class Imbalance**

        SMOTE

        **Threshold Optimization**

        F1-Score based decision threshold

        **Performance**

        - ROC-AUC: 0.9642
        - PR-AUC: 0.8082
        - Precision: 95.95%
        - Recall: 74.74%
        - F1-Score: 0.8402

        **Features**

        - Transaction Time
        - Transaction Amount
        - PCA features V1-V28

        The model predicts the probability that a transaction
        is fraudulent and applies an optimized decision
        threshold to classify the transaction.
        """
    )