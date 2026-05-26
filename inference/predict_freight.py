import joblib
import pandas as pd


MODEL_PATH = "models/predict_freight_model.pkl"


def load_model(model_path: str = MODEL_PATH):
    """
    Load trained freight cost prediction model.
    """

    with open(model_path, "rb") as f:

        model = joblib.load(f)

    return model


def preprocess_input(input_data):
    """
    Convert dictionary input into DataFrame.
    """

    input_df = pd.DataFrame(input_data)

    return input_df


def predict_freight_cost(input_data):
    """
    Predict freight cost for vendor invoices.

    Parameters
    ----------
    input_data : dict

    Returns
    -------
    pd.DataFrame
    """

    model = load_model()

    input_df = preprocess_input(input_data)

    predictions = model.predict(input_df)

    input_df["Predicted_Freight"] = (
        predictions.round(2)
    )

    return input_df


if __name__ == "__main__":

    # Example local testing

    sample_data = {

        "Dollars": [
            18500,
            9000,
            3000,
            200
        ]
    }

    prediction = predict_freight_cost(
        sample_data
    )

    print("\nPrediction Results:\n")

    print(prediction)