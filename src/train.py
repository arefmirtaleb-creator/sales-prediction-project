from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


def load_data(file_path):
    """
    Load the dataset from a CSV file.
    """
    df = pd.read_csv(file_path)

    # Remove unnecessary index-like columns if they exist
    unnamed_columns = [col for col in df.columns if "Unnamed" in col]
    if unnamed_columns:
        df = df.drop(columns=unnamed_columns)

    return df


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """
    Train linear and polynomial regression models,
    compare them, and return the best model.
    """
    results = []

    # 1) Baseline: Linear Regression
    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)
    linear_predictions = linear_model.predict(X_test)

    linear_rmse = mean_squared_error(y_test, linear_predictions) ** 0.5
    linear_r2 = r2_score(y_test, linear_predictions)

    results.append({
        "model_name": "Linear Regression",
        "degree": 1,
        "rmse": linear_rmse,
        "r2": linear_r2,
        "model": linear_model
    })

    # 2) Polynomial Regression with different degrees
    for degree in [2, 3, 4]:
        polynomial_model = Pipeline([
            ("poly_features", PolynomialFeatures(degree=degree, include_bias=False)),
            ("linear_regression", LinearRegression())
        ])

        polynomial_model.fit(X_train, y_train)
        polynomial_predictions = polynomial_model.predict(X_test)

        polynomial_rmse = mean_squared_error(y_test, polynomial_predictions) ** 0.5
        polynomial_r2 = r2_score(y_test, polynomial_predictions)

        results.append({
            "model_name": "Polynomial Regression",
            "degree": degree,
            "rmse": polynomial_rmse,
            "r2": polynomial_r2,
            "model": polynomial_model
        })

    # Sort models by RMSE (lower is better)
    results = sorted(results, key=lambda x: x["rmse"])
    best_result = results[0]

    return best_result, results


def save_model(model, output_path):
    """
    Save the trained model to disk.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)


def main():
    # Project root path
    project_root = Path(__file__).resolve().parent.parent

    # Data and model paths
    data_path = project_root / "data" / "advertising.csv"
    model_path = project_root / "models" / "best_model.joblib"

    # Load data
    df = load_data(data_path)

    print("\n[INFO] First 5 rows of the dataset:")
    print(df.head())

    print("\n[INFO] Dataset columns:")
    print(df.columns.tolist())

    # Features and target
    X = df[["TV", "radio", "newspaper"]]
    y = df["sales"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train and evaluate
    best_result, all_results = train_and_evaluate_models(X_train, X_test, y_train, y_test)

    print("\n[INFO] Model comparison results:")
    for result in all_results:
        print(
            f"{result['model_name']} (degree={result['degree']}): "
            f"RMSE={result['rmse']:.4f}, R2={result['r2']:.4f}"
        )

    print("\n[INFO] Best model selected:")
    print(
        f"{best_result['model_name']} (degree={best_result['degree']}) | "
        f"RMSE={best_result['rmse']:.4f}, R2={best_result['r2']:.4f}"
    )

    # Save best model
    save_model(best_result["model"], model_path)
    print(f"\n[INFO] Best model saved to: {model_path}")


if __name__ == "__main__":
    main()
