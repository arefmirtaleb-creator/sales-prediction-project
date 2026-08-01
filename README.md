# sales-prediction-project
“End-to-end Polynomial Regression project for predicting product sales using real-world advertising data.”

# Advertising Sales Predictor

An end-to-end Machine Learning project using **Polynomial Regression** to predict product sales based on advertising budgets across multiple channels (TV, Radio, and Newspaper). This project demonstrates a production-ready ML workflow, including pipeline-based data preprocessing, model selection, local environment configuration, and Docker containerization.

## 🚀 Project Overview

In this project, we explore the non-linear relationships between advertising spendings and product sales. 
- **Goal:** Build a regression model that accurately forecasts sales based on advertising expenditures.
- **Dataset:** The classic ISLR Advertising dataset containing spending metrics for TV, Radio, and Newspaper channels alongside total sales.
- **Methodology:** We compared a baseline Multiple Linear Regression model against Polynomial Regression models of degrees 2, 3, and 4. Pipelines were utilized to avoid data leakage and pack preprocessing (`PolynomialFeatures`) with the estimator.

---

## 📁 Project Structure

```text
├── data/
│   └── advertising.csv          # Local copy of the dataset
├── models/
│   └── best_model.joblib        # Trained Joblib model (Degree 3 Polynomial Pipeline)
├── src/
│   ├── download_data.py         # Utility script to download/refresh the dataset
│   ├── train.py                 # Training script with model comparison & selection
│   └── predict.py               # Inference script for single or batch predictions
├── .dockerignore                # Excludes local venv and caches from Docker context
├── .gitignore                   # Excludes venv, cached models, and IDE files from Git
├── Dockerfile                   # Linux-based container definition
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## 🛠️ Local Setup & Installation

Follow these steps to run the project locally on your machine.

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/advertising-sales-predictor.git
cd advertising-sales-predictor
```

### 2. Set Up a Virtual Environment (venv)
Create and activate a clean Python environment:

*   **Windows (PowerShell):**
    ```powershell
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    ```
*   **macOS / Linux:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

### 3. Install Dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 📈 Workflow & Usage

### Step 1: Download the Data
If the dataset is not already present in the `data/` folder, run the utility script to download it:
```bash
python src/download_data.py
```

### Step 2: Train & Evaluate Models
Run the training script to compare Linear and Polynomial models. The script automatically saves the model with the lowest Root Mean Squared Error (RMSE) into the `models/` directory:
```bash
python src/train.py
```

*The output will show evaluation metrics ($R^2$ and $RMSE$) for each model, highlighting the selected champion.*

### Step 3: Run Inference (Predictions)
Run predictions using the best saved model:
```bash
python src/predict.py
```
*You can modify `predict.py` to test different advertising budgets or plug in new values.*

---

## 🐳 Running with Docker

This project is fully containerized, allowing you to run predictions without installing Python or dependencies locally.

### 1. Build the Docker Image
Ensure you have Docker Desktop running, then build the image:
```bash
docker build -t advertising-sales-predictor .
```

### 2. Run the Container
Run the container to execute default predictions:
```bash
docker run --rm advertising-sales-predictor
```

---

## 📊 Results Summary

During the model evaluation phase, we evaluated multiple degrees of Polynomial Regression against a standard Linear Regression. The best performer was:

- **Model:** Polynomial Regression (Degree 3)
- **Primary Metric:** Lowest Test RMSE (Root Mean Squared Error)
- **Interpretation:** Using polynomial features allows the model to capture interaction effects (e.g., how advertising on TV works synergy with Radio), resulting in significantly more accurate predictions compared to simple linear combinations.

---
