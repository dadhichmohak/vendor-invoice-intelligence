import joblib
import pandas as pd


MODEL_PATH = "models/invoice_risk_model.pkl"

SCALER_PATH = "models/scaler.pkl"


FEATURE_COLUMNS = [
    'invoice_quantity',
    'invoice_dollars',
    'Freight',
    'total_brands',
    'total_item_quantity',
    'days_po_to_invoice',
    'total_item_dollars'
]


def load_model(model_path: str = MODEL_PATH):
    """
    Load trained invoice flagging model.
    """

    with open(model_path, "rb") as f:

        model = joblib.load(f)

    return model


def load_scaler(scaler_path: str = SCALER_PATH):
    """
    Load trained scaler.
    """

    with open(scaler_path, "rb") as f:

        scaler = joblib.load(f)

    return scaler


def preprocess_input(input_data):
    """
    Convert dictionary input into DataFrame.
    """

    input_df = pd.DataFrame(input_data)

    # Ensure proper feature order
    input_df = input_df[FEATURE_COLUMNS]

    return input_df


def predict_invoice_flag(input_data):
    """
    Predict invoice risk flag.

    Parameters
    ----------
    input_data : dict

    Returns
    -------
    pd.DataFrame
    """

    # Load model
    model = load_model()

    # Load scaler
    scaler = load_scaler()

    # Convert input to DataFrame
    input_df = preprocess_input(input_data)

    # Scale input
    scaled_data = scaler.transform(input_df)

    # Predict
    predictions = model.predict(scaled_data)

    # Prediction probabilities
    probabilities = model.predict_proba(
        scaled_data
    )[:, 1]

    # Add outputs
    input_df["Predicted_Flag"] = predictions

    input_df["Risk_Probability"] = (
        probabilities.round(3)
    )

    input_df["Risk_Status"] = input_df[
        "Predicted_Flag"
    ].map({
        0: "Normal",
        1: "Flag for Review"
    })

    return input_df


if __name__ == "__main__":

    # Example local testing

    sample_data = {

        "invoice_quantity": [
            120,
            300,
            50
        ],

        "invoice_dollars": [
            18000,
            45000,
            352.95
        ],

        "Freight": [
            1200,
            5000,
            1.73
        ],

        "total_brands": [
            4,
            8,
            2
        ],

        "total_item_quantity": [
            110,
            280,
            162
        ],

        "days_po_to_invoice": [
            5,
            18,
            4
        ],

        "total_item_dollars": [
            17950,
            42000,
            2476
        ]
    }

    prediction = predict_invoice_flag(
        sample_data
    )

    print("\nPrediction Results:\n")

    print(prediction)