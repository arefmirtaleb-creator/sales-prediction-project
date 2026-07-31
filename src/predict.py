"""
Prediction script for the Polynomial Regression model.
Loads the trained model and makes sales predictions based on advertising spend.
"""

from pathlib import Path
import joblib
import pandas as pd


def load_model(model_path):
    """
    Load the trained model from disk.
    """
    return joblib.load(model_path)


def predict_sales(model, tv, radio, newspaper):
    """
    Predict sales based on advertising budget.

    Parameters:
        model: trained sklearn pipeline
        tv (float): TV advertising budget
        radio (float): Radio advertising budget
        newspaper (float): Newspaper advertising budget

    Returns:
        float: predicted sales
    """
    input_data = pd.DataFrame({
        "TV": [tv],
        "radio": [radio],
        "newspaper": [newspaper]
    })

    prediction = model.predict(input_data)
    return prediction[0]


def predict_batch(model, inputs):
    """
    Predict sales for multiple inputs at once.

    Parameters:
        model: trained sklearn pipeline
        inputs (list of dict): each dict has keys TV, radio, newspaper

    Returns:
        list of float: predicted sales for each input
    """
    input_data = pd.DataFrame(inputs)
    predictions = model.predict(input_data)
    return predictions.tolist()


def main():
    # Project root path
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / "models" / "best_model.joblib"

    # Load the saved model
    model = load_model(model_path)
    print(f"[INFO] Model loaded from: {model_path}\n")

    # --- Single prediction ---
    tv = 230.1
    radio = 37.8
    newspaper = 69.2

    sales = predict_sales(model, tv, radio, newspaper)

    print("=" * 40)
    print("Single Prediction")
    print("=" * 40)
    print(f"  TV:        {tv}")
    print(f"  Radio:     {radio}")
    print(f"  Newspaper: {newspaper}")
    print(f"  -> Predicted Sales: {sales:.2f}\n")

    # --- Batch prediction ---
    batch_inputs = [
        {"TV": 230.1, "radio": 37.8, "newspaper": 69.2},
        {"TV": 44.5,  "radio": 39.3, "newspaper": 45.1},
        {"TV": 100.0, "radio": 20.0, "newspaper": 10.0},
        {"TV": 250.0, "radio": 50.0, "newspaper": 80.0},
    ]

    batch_sales = predict_batch(model, batch_inputs)

    print("=" * 40)
    print("Batch Prediction")
    print("=" * 40)
    for i, (inp, sale) in enumerate(zip(batch_inputs, batch_sales), start=1):
        print(f"  Sample {i}: TV={inp['TV']}, Radio={inp['radio']}, "
              f"Newspaper={inp['newspaper']} -> Sales={sale:.2f}")


if __name__ == "__main__":
    main()
